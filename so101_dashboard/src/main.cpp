// SO-101 dashboard: one raylib window with docked ImGui panels; ROS runs on a background thread.
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <string>
#include <thread>
#include <tuple>

#include <imgui.h>
#include <implot.h>
#include <raylib.h>
#include <rlImGui.h>
#include <rclcpp/rclcpp.hpp>

#include "camera_view.hpp"
#include "layout.hpp"
#include "panels.hpp"
#include "queue.hpp"
#include "recorder.hpp"
#include "robot_view.hpp"
#include "ros_link.hpp"
#include "tasks.hpp"
#include "theme.hpp"
#include "virtual_mouse.hpp"

namespace sd = so101_dashboard;

namespace
{

constexpr float STATUS_BAR_H = 36.0f;

// F12 or `kill -USR1 <pid>` saves so101_dashboard.png into the working directory.
std::atomic<bool> screenshot_requested{false};

// Saved panel layout: ~/.local/state/so101_dashboard/imgui.ini
std::string layout_file()
{
  const char * home = std::getenv("HOME");
  const std::filesystem::path dir = std::filesystem::path(home ? home : ".") / ".local/state/so101_dashboard";
  std::filesystem::create_directories(dir);
  return (dir / "imgui.ini").string();
}

}  // namespace

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  std::signal(SIGUSR1, [](int) {screenshot_requested = true;});
  sd::State state;
  auto node = std::make_shared<sd::RosLink>(state);
  sd::TaskRunner tasks(node, state);
  rclcpp::executors::MultiThreadedExecutor executor;
  executor.add_node(node);
  std::thread ros_thread([&executor] {executor.spin();});

  // SO101_DASHBOARD_UNCAPPED=1 (tests): no vsync, no frame cap, to measure the frame rate
  const char * uncapped_env = std::getenv("SO101_DASHBOARD_UNCAPPED");
  const bool uncapped = uncapped_env && std::string(uncapped_env) == "1";
  // SO101_DASHBOARD_HEADLESS=1920x1080: no window on the screen, driven by the test hook and recorded (`rec`)
  int width = 1600, height = 960;
  const char * headless_env = std::getenv("SO101_DASHBOARD_HEADLESS");
  const bool headless = headless_env && std::sscanf(headless_env, "%dx%d", &width, &height) == 2;
  SetConfigFlags(FLAG_WINDOW_RESIZABLE | FLAG_MSAA_4X_HINT | (headless ? FLAG_WINDOW_HIDDEN : 0) |
    (uncapped ? 0 : FLAG_VSYNC_HINT));
  // SO101_DASHBOARD_TITLE: another window title, e.g. for a test instance next to the real one
  const char * title = std::getenv("SO101_DASHBOARD_TITLE");
  InitWindow(width, height, title && *title ? title : "SO-101 // MISSION CONTROL");
  SetWindowMinSize(900, 600);
  SetTargetFPS(uncapped ? 0 : 60);
  SetExitKey(KEY_NULL);   // Esc must not close the window

  rlImGuiSetLoadFontsCallback(sd::theme::load_fonts);
  rlImGuiSetup(true);
  ImPlot::CreateContext();
  sd::theme::apply_style();
  ImGuiIO & io = ImGui::GetIO();
  io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
  const std::string ini = layout_file();
  io.IniFilename = ini.c_str();
  sd::Layout layout;
  auto view = std::make_unique<sd::RobotView>();
  auto camera = std::make_unique<sd::CameraView>(sd::FEED_WRIST, sd::WIN_CAMERA);
  auto top_camera = std::make_unique<sd::CameraView>(sd::FEED_TOP, sd::WIN_TOP_CAMERA);

  auto recorder = std::make_unique<sd::Recorder>();   // F9
  sd::VirtualMouse mouse;

  using Clock = std::chrono::steady_clock;
  const auto ms_since = [](Clock::time_point t) {
      return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
    };
  while (!WindowShouldClose() && rclcpp::ok()) {
    const auto frame_start = Clock::now();
    BeginDrawing();
    ClearBackground(sd::theme::to_raylib(sd::theme::BG));
    {   // the test hook's input and recording commands; the 3D view runs the others
      std::deque<std::string> commands;
      {
        std::lock_guard<std::mutex> lock(state.mutex);
        commands.swap(state.test_commands);
      }
      std::deque<std::string> others;
      for (const auto & c : commands) {
        if (c.rfind("rec ", 0) == 0) {   // rec FILE.mp4 | rec stop
          if (c == "rec stop") {
            recorder->stop();
          } else {
            recorder->start(c.substr(4));
          }
        } else if (!mouse.add(c)) {
          others.push_back(c);
        }
      }
      std::lock_guard<std::mutex> lock(state.mutex);
      state.view_commands.insert(state.view_commands.end(), others.begin(), others.end());
    }
    mouse.update(GetTime());
    io.MouseDrawCursor = mouse.used() || recorder->active();   // the system's cursor is not in the picture
    ImGui::GetStyle().MouseCursorScale = recorder->active() ? 1.6f : 1.0f;
    rlImGuiBegin();
    if (ImGui::IsKeyPressed(ImGuiKey_F9, false)) {
      if (recorder->active()) {
        recorder->stop();
      } else {
        recorder->start();
      }
      std::lock_guard<std::mutex> lock(state.mutex);
      state.selection.message = recorder->message();
      state.selection.message_at = sd::now_s();
    }
    layout.begin_frame(STATUS_BAR_H);
    // STOP while a task runs, else drop the selection
    if (IsKeyPressed(KEY_ESCAPE) || ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
      TraceLog(LOG_INFO, "Esc");
      bool running;
      {
        std::lock_guard<std::mutex> lock(state.mutex);
        running = state.task.running;
        if (!running && !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup)) {
          auto & sel = state.selection;
          sel.cube = sel.stack_on = -1;
          sel.has_goal = sel.has_target = false;
        }
        state.drag = sd::CubeDrag{};   // a drag under way is dropped nowhere
      }
      if (running) {
        tasks.stop();
      }
    }
    {
      std::string focus;
      {
        std::lock_guard<std::mutex> lock(state.mutex);
        focus.swap(state.focus_window);
      }
      if (!focus.empty()) {
        ImGui::SetWindowFocus(focus.c_str());
      }
    }
    // a closed panel is not drawn at all (and a closed camera panel stops the image subscription)
    if (bool * open = layout.open(sd::WIN_VIEW); *open) {
      const auto view_start = Clock::now();
      view->draw(state, tasks, open);
      state.perf.add_view(ms_since(view_start));   // GUI thread only, no lock
    }
    for (auto & [feed, win, view] : {std::tuple{sd::FEED_WRIST, sd::WIN_CAMERA, camera.get()},
        std::tuple{sd::FEED_TOP, sd::WIN_TOP_CAMERA, top_camera.get()}})
    {
      bool * open = layout.open(win);
      {
        std::lock_guard<std::mutex> lock(state.mutex);
        state.feeds[feed].shown = *open;
      }
      if (*open) {
        view->draw(state, open);
      }
    }
    if (bool * open = layout.open(sd::WIN_TASKS); *open) {
      sd::draw_tasks(state, tasks, open);
    }
    if (bool * open = layout.open(sd::WIN_TASK_LOG); *open) {
      sd::draw_task_log(state, open);
    }
    if (bool * open = layout.open(sd::WIN_JOINTS); *open) {
      sd::draw_joints(state, open);
    }
    sd::run_queue(state, tasks);   // the queue runs with its panel closed too
    if (bool * open = layout.open(sd::WIN_QUEUE); *open) {
      sd::draw_queue(state, tasks, open);
    }
    if (bool * open = layout.open(sd::WIN_PLOTS); *open) {
      sd::draw_plots(state, open);
    }
    sd::draw_status_bar(state, tasks, STATUS_BAR_H);
    if (recorder->active()) {
      recorder->begin();
      ClearBackground(sd::theme::to_raylib(sd::theme::BG));
      rlImGuiEnd();
      recorder->end();
    } else {
      rlImGuiEnd();
    }
    EndDrawing();
    state.perf.add_frame(ms_since(frame_start));
    std::string shot;
    {
      std::lock_guard<std::mutex> lock(state.mutex);
      shot.swap(state.screenshot);   // the test hook's named screenshot
    }
    if (IsKeyPressed(KEY_F12) || screenshot_requested.exchange(false)) {
      shot = "so101_dashboard.png";
    }
    if (!shot.empty()) {
      TakeScreenshot(shot.c_str());
    }
  }

  view.reset();   // GPU resources go before the window
  camera.reset();
  top_camera.reset();
  recorder.reset();
  ImPlot::DestroyContext();
  rlImGuiShutdown();
  CloseWindow();
  executor.cancel();
  ros_thread.join();
  rclcpp::shutdown();
  return 0;
}
