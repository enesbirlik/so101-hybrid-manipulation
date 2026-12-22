#include "panels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <ctime>

#include <imgui.h>
#include <implot.h>

#include <ament_index_cpp/get_package_prefix.hpp>

#include "pick_place_ui.hpp"
#include "tasks.hpp"
#include "theme.hpp"

namespace so101_dashboard
{

namespace
{

constexpr double STALE_S = 0.5;       // no message for this long: the link is down
constexpr double TEMP_WARN_C = 50.0;
constexpr double TEMP_HOT_C = 60.0;
constexpr double LOAD_WARN = 60.0;    // % of the torque limit
constexpr double VOLT_LOW = 11.0;     // 12 V supply
constexpr double TREND_SECONDS = 10.0;
constexpr size_t MAX_PLOT_POINTS = 1500;   // per joint

// What the plots (and the table's trend column) show.
enum Metric {POSITION, LOAD, CURRENT, TEMPERATURE};
const char * METRIC_NAMES[] = {"position deg", "load %", "current mA", "temperature C"};
int metric = POSITION;

double deg(double rad) {return rad * 180.0 / M_PI;}

const History & history(const Joint & j, int m)
{
  return m == LOAD ? j.load_hist : m == CURRENT ? j.current_hist :
         m == TEMPERATURE ? j.temperature_hist : j.position_hist;
}

// One colour per joint, base to gripper.
const ImVec4 & joint_colour(size_t i)
{
  static const ImVec4 colours[] = {theme::CYAN, theme::AMBER, theme::ROSE, theme::OK,
    ImVec4(0.62f, 0.55f, 1.0f, 1.0f), theme::TEXT};
  return colours[i % IM_ARRAYSIZE(colours)];
}

void label_value(const char * label, const char * value, const ImVec4 & colour)
{
  ImGui::TextColored(theme::DIM, "%s", label);
  ImGui::SameLine();
  ImGui::TextColored(colour, "%s", value);
}

// A number, or a dim dash without data.
void cell(double v, const char * fmt, const ImVec4 & colour)
{
  if (std::isfinite(v)) {
    ImGui::TextColored(colour, fmt, v);
  } else {
    ImGui::TextColored(theme::DIM, "     -");
  }
}

// Signed horizontal bar centred on zero, |v| up to 100.
void load_bar(double v)
{
  const ImVec2 p = ImGui::GetCursorScreenPos();
  const float w = ImGui::GetContentRegionAvail().x, h = 8.0f;
  const float y = p.y + ImGui::GetTextLineHeight() / 2 - h / 2 + 2;
  ImDrawList * dl = ImGui::GetWindowDrawList();
  dl->AddRectFilled(ImVec2(p.x, y), ImVec2(p.x + w, y + h), ImGui::GetColorU32(ImVec4(1, 1, 1, 0.04f)));
  dl->AddLine(ImVec2(p.x + w / 2, y - 2), ImVec2(p.x + w / 2, y + h + 2), ImGui::GetColorU32(theme::BORDER));
  if (std::isfinite(v)) {
    const float x = p.x + w / 2 + static_cast<float>(std::clamp(v, -100.0, 100.0) / 100.0) * w / 2;
    dl->AddRectFilled(ImVec2(std::min(x, p.x + w / 2), y), ImVec2(std::max(x, p.x + w / 2), y + h),
      ImGui::GetColorU32(std::abs(v) > LOAD_WARN ? theme::AMBER : theme::CYAN));
  }
  ImGui::Dummy(ImVec2(w, ImGui::GetTextLineHeight()));
}

const ImVec4 & temperature_colour(double c)
{
  return c > TEMP_HOT_C ? theme::ALERT : c > TEMP_WARN_C ? theme::AMBER : theme::TEXT;
}

bool stop_button(ImVec2 size)
{
  const ImVec4 & c = theme::ALERT;
  ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(c.x, c.y, c.z, 0.3f));
  ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(c.x, c.y, c.z, 0.55f));
  ImGui::PushStyleColor(ImGuiCol_ButtonActive, c);
  ImGui::PushStyleColor(ImGuiCol_Border, c);
  const bool pressed = ImGui::Button("STOP", size);
  ImGui::PopStyleColor(4);
  ImGui::SetItemTooltip("the arm holds where it is; the running task and the queue end (Esc while a task runs)");
  return pressed;
}

void push_amber()
{
  ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(theme::AMBER.x, theme::AMBER.y, theme::AMBER.z, 0.35f));
  ImGui::PushStyleColor(ImGuiCol_Border, theme::AMBER);
}

}  // namespace

void draw_joints(State & state, bool * open)
{
  if (!ImGui::Begin(WIN_JOINTS, open)) {
    ImGui::End();
    return;
  }
  std::vector<double> t, v;
  const double now = now_s();
  std::lock_guard<std::mutex> lock(state.mutex);
  if (state.joint_order.empty()) {
    ImGui::TextColored(theme::DIM, "waiting for /joint_states ...");
    ImGui::End();
    return;
  }
  // right-click a header to hide or show columns; widths and order are saved with the layout
  const ImGuiTableFlags flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_Hideable |
    ImGuiTableFlags_Resizable | ImGuiTableFlags_Reorderable | ImGuiTableFlags_SizingFixedFit |
    ImGuiTableFlags_ScrollY;
  if (ImGui::BeginTable("joints", 9, flags)) {
    ImGui::TableSetupScrollFreeze(1, 1);
    ImGui::TableSetupColumn("JOINT", ImGuiTableColumnFlags_NoHide, 120);
    ImGui::TableSetupColumn("POS deg", 0, 70);
    ImGui::TableSetupColumn("VEL deg/s", 0, 80);
    ImGui::TableSetupColumn("LOAD %", 0, 64);
    ImGui::TableSetupColumn("LOAD", 0, 110);
    ImGui::TableSetupColumn("CURRENT mA", 0, 90);
    ImGui::TableSetupColumn("TEMP C", 0, 60);
    ImGui::TableSetupColumn("VOLT V", 0, 60);
    ImGui::TableSetupColumn("TREND", ImGuiTableColumnFlags_DefaultHide | ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableHeadersRow();
    for (const auto & name : state.joint_order) {
      const Joint & j = state.joints.at(name);
      ImGui::TableNextRow(ImGuiTableRowFlags_None, 28);
      ImGui::TableNextColumn();
      ImGui::AlignTextToFramePadding();
      ImGui::TextUnformatted(name.c_str());
      ImGui::TableNextColumn();
      cell(deg(j.position), "%+7.1f", theme::CYAN);
      ImGui::TableNextColumn();
      const double vel = deg(j.velocity);
      cell(vel, "%+7.1f", std::abs(vel) > 1.0 ? theme::AMBER : theme::DIM);
      ImGui::TableNextColumn();
      cell(j.load, "%+6.1f", std::abs(j.load) > LOAD_WARN ? theme::AMBER : theme::TEXT);
      ImGui::TableNextColumn();
      load_bar(j.load);
      ImGui::TableNextColumn();
      cell(j.current * 1000.0, "%6.0f", theme::TEXT);
      ImGui::TableNextColumn();
      cell(j.temperature, "%5.0f", temperature_colour(j.temperature));
      ImGui::TableNextColumn();
      cell(j.voltage, "%5.1f", j.voltage < VOLT_LOW ? theme::AMBER : theme::TEXT);
      if (ImGui::TableNextColumn()) {   // only when the trend column is shown
        history(j, metric).ordered(t, v);
        ImGui::PushID(name.c_str());
        if (ImPlot::BeginPlot("##trend", ImVec2(-1, 24), ImPlotFlags_CanvasOnly | ImPlotFlags_NoInputs)) {
          ImPlot::SetupAxes(nullptr, nullptr, ImPlotAxisFlags_NoDecorations,
            ImPlotAxisFlags_NoDecorations | ImPlotAxisFlags_AutoFit);
          ImPlot::SetupAxisLimits(ImAxis_X1, now - TREND_SECONDS, now, ImPlotCond_Always);
          ImPlotSpec spec;
          spec.LineColor = theme::CYAN;
          spec.LineWeight = 1.5f;
          ImPlot::PlotLine("##p", t.data(), v.data(), static_cast<int>(t.size()), spec);
          ImPlot::EndPlot();
        }
        ImGui::PopID();
      }
    }
    ImGui::EndTable();
  }
  ImGui::End();
}

void draw_plots(State & state, bool * open)
{
  static int window = 1;   // index into SPANS
  static const double SPANS[] = {10.0, 30.0, 60.0};
  static bool paused = false;
  static double frozen_at = 0.0;
  if (!ImGui::Begin(WIN_PLOTS, open)) {
    ImGui::End();
    return;
  }
  ImGui::SetNextItemWidth(170);
  ImGui::Combo("##metric", &metric, METRIC_NAMES, IM_ARRAYSIZE(METRIC_NAMES));
  for (int i = 0; i < IM_ARRAYSIZE(SPANS); ++i) {
    ImGui::SameLine();
    char label[16];
    snprintf(label, sizeof(label), "%.0f s", SPANS[i]);
    ImGui::RadioButton(label, &window, i);
  }
  ImGui::SameLine(0, 20);
  if (ImGui::Checkbox("pause", &paused) && paused) {
    frozen_at = now_s();
  }
  const double now = paused ? frozen_at : now_s();
  const double span = SPANS[window];

  std::vector<std::string> names;
  std::vector<std::vector<double>> ts, vs;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    for (const auto & name : state.joint_order) {
      names.push_back(name);
      ts.emplace_back();
      vs.emplace_back();
      history(state.joints.at(name), metric).ordered(ts.back(), vs.back());
      // no more points than pixels: keep every k-th sample
      const size_t k = std::max<size_t>(1, ts.back().size() / MAX_PLOT_POINTS);
      size_t n = 0;
      for (size_t i = 0; i < ts.back().size(); i += k, ++n) {
        ts.back()[n] = ts.back()[i] - now;   // seconds before now
        vs.back()[n] = vs.back()[i];
      }
      ts.back().resize(n);
      vs.back().resize(n);
    }
  }
  // click a joint in the legend to hide it
  if (ImPlot::BeginPlot("##plots", ImVec2(-1, -1), ImPlotFlags_NoTitle)) {
    ImPlot::SetupAxes("s", METRIC_NAMES[metric], 0, ImPlotAxisFlags_AutoFit);
    ImPlot::SetupAxisLimits(ImAxis_X1, -span, 0, ImPlotCond_Always);
    ImPlot::SetupLegend(ImPlotLocation_NorthWest, ImPlotLegendFlags_Horizontal);
    for (size_t i = 0; i < names.size(); ++i) {
      ImPlotSpec spec;
      spec.LineColor = joint_colour(i);
      spec.LineWeight = 1.5f;
      ImPlot::PlotLine(names[i].c_str(), ts[i].data(), vs[i].data(), static_cast<int>(ts[i].size()), spec);
    }
    ImPlot::EndPlot();
  }
  ImGui::End();
}

void draw_tasks(State & state, TaskRunner & tasks, bool * open)
{
  struct Planner {const char * label, * pipeline, * planner;};
  static const Planner planners[] = {
    {"Pilz PTP", "pilz_industrial_motion_planner", "PTP"}, {"OMPL RRTConnect", "ompl", "RRTConnect"}};
  static int planner = 0;
  static MotionOptions options;
  if (!ImGui::Begin(WIN_TASKS, open)) {
    ImGui::End();
    return;
  }
  TaskStatus task;
  double torque;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    task = state.task;
    torque = state.torque;
  }
  const double now = now_s();
  const bool limp = torque == 0.0;   // NAN (no torque switch) counts as on

  // status line + STOP (also in the status bar)
  const float right = ImGui::GetContentRegionMax().x;   // without the scroll bar
  ImGui::AlignTextToFramePadding();
  if (task.running) {
    ImGui::TextColored(static_cast<int>(now * 2) % 2 == 0 ? theme::AMBER : theme::DIM, "*");
    ImGui::SameLine();
    ImGui::TextColored(theme::AMBER, "%s", task.label.c_str());
    ImGui::SameLine();
    ImGui::TextColored(theme::DIM, "%s  %.1f s", task.phase.c_str(), now - task.started);
  } else {
    ImGui::TextColored(theme::OK, "IDLE");
  }
  ImGui::SameLine(right - 150);
  if (stop_button(ImVec2(150, 0))) {
    tasks.stop();
  }
  if (task.running && !task.detail.empty()) {   // pick/place feedback
    ImGui::PushStyleColor(ImGuiCol_Text, theme::DIM);
    ImGui::TextWrapped("%s", task.detail.c_str());
    ImGui::PopStyleColor();
  }

  // torque: switching it off takes a second click within CONFIRM_S, because the arm drops
  static double confirm_until = 0.0;
  constexpr double CONFIRM_S = 3.0;
  const bool armed = !limp && now < confirm_until;
  ImGui::AlignTextToFramePadding();
  if (std::isnan(torque)) {
    ImGui::TextColored(theme::DIM, "torque ?");
  } else if (armed) {
    ImGui::TextColored(theme::AMBER, "support the arm: it will drop");
  } else {
    ImGui::TextColored(limp ? theme::AMBER : theme::DIM, limp ? "torque off: the arm moves freely" : "torque on");
  }
  ImGui::SameLine(right - 150);
  ImGui::BeginDisabled(std::isnan(torque));
  if (armed || limp) {
    push_amber();
  }
  if (ImGui::Button(limp ? "TORQUE ON" : armed ? "CLICK AGAIN" : "TORQUE OFF", ImVec2(150, 0))) {
    if (limp) {
      tasks.set_torque(true);
    } else if (armed) {
      tasks.set_torque(false);
      confirm_until = 0.0;
    } else {
      confirm_until = now + CONFIRM_S;
    }
  }
  if (armed || limp) {
    ImGui::PopStyleColor(2);
  }
  ImGui::SetItemTooltip(limp ? "holds the present pose; the controllers restart" : "all servos go limp: support the arm first");
  ImGui::EndDisabled();

  // the arm: two rows of equal buttons over the whole width
  ImGui::SeparatorText("ARM");
  const bool online = tasks.move_group_online();
  const CubeUi cubes = cube_ui(state, tasks);
  const float gap = ImGui::GetStyle().ItemSpacing.x;
  const float avail = ImGui::GetContentRegionAvail().x;
  const auto cell = [&](int columns) {return ImVec2((avail - gap * (columns - 1)) / columns, 32);};
  const auto named = [&](const char * label, const char * group, const char * name, const char * tip, ImVec2 size) {
      ImGui::BeginDisabled(task.running || limp || !online);
      if (ImGui::Button(label, size)) {
        tasks.start_named(label, group, name, options);
      }
      ImGui::EndDisabled();
      if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled | ImGuiHoveredFlags_DelayShort)) {
        ImGui::SetTooltip("%s", !online ? "move_group is offline" : task.running ? "a task is running" :
          limp ? "the torque is off" : tip);
      }
    };
  const auto script = [&](const char * label, const char * file, const char * tip, ImVec2 size) {
      ImGui::BeginDisabled(task.running || limp);
      if (ImGui::Button(label, size)) {
        tasks.start_process(label, {ament_index_cpp::get_package_prefix("so101_bringup") + "/lib/so101_bringup/" + file});
      }
      ImGui::EndDisabled();
      ImGui::SetItemTooltip("%s", tip);
    };
  const char * no_look = look_blocked(cubes);
  ImGui::BeginDisabled(no_look != nullptr);
  if (ImGui::Button("LOOK", cell(4))) {
    tasks.start_look();
  }
  ImGui::EndDisabled();
  if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled | ImGuiHoveredFlags_DelayShort)) {
    ImGui::SetTooltip("%s", no_look ? no_look : "the hand up, the table free to see (/cube_pick_place/overview)");
  }
  ImGui::SameLine();
  named("READY", "arm", "ready", "over the table, jaws straight down", cell(4));
  ImGui::SameLine();
  named("ZERO", "arm", "zero", "all joints to 0", cell(4));
  ImGui::SameLine();
  named("REST", "arm", "rest", "fold into the rest pose", cell(4));
  named("OPEN", "gripper", "open", "open the gripper", cell(5));
  ImGui::SameLine();
  named("CLOSE", "gripper", "closed", "close the gripper", cell(5));
  ImGui::SameLine();
  script("UNFOLD", "so101_ready.py", "out of the folded rest, elbow first (so101_ready.py)", cell(5));
  ImGui::SameLine();
  script("LIFT", "so101_lift.py", "hand straight up 4 cm, without MoveIt: when it rests on the table\n"
    "(MoveIt then sees it inside the table and will not plan) (so101_lift.py)", cell(5));
  ImGui::SameLine();
  // SHOW: fast moves, so a second click within CONFIRM_S, like the torque
  static double show_until = 0.0;
  const bool show_armed = now < show_until;
  ImGui::BeginDisabled(task.running || limp || holding(cubes));
  if (show_armed) {
    push_amber();
  }
  if (ImGui::Button(show_armed ? "GO?" : "SHOW", cell(5))) {
    if (show_armed) {
      start_show(tasks);
      show_until = 0.0;
    } else {
      show_until = now + CONFIRM_S;
    }
  }
  if (show_armed) {
    ImGui::PopStyleColor(2);
  }
  ImGui::EndDisabled();
  ImGui::SetItemTooltip("the choreography, two loops: FAST, and it does not see people (so101_showcase.py)");
  if (show_armed) {
    ImGui::TextColored(theme::AMBER, "SHOW is fast and does not see people: hands off, then GO?");
  }

  // cube pick and place (so101_manipulation)
  ImGui::Spacing();
  draw_cube_section(state, tasks);

  // settings, folded away by default
  ImGui::Spacing();
  if (ImGui::CollapsingHeader("settings")) {
    draw_fast_calibration(state, tasks);
    ImGui::SetNextItemWidth(170);
    if (ImGui::Combo("planner", &planner, [](void *, int i) {return planners[i].label;}, nullptr,
      IM_ARRAYSIZE(planners)))
    {
      options.pipeline = planners[planner].pipeline;
      options.planner = planners[planner].planner;
    }
    float vel = static_cast<float>(options.velocity), acc = static_cast<float>(options.acceleration);
    ImGui::SetNextItemWidth(170);
    if (ImGui::SliderFloat("velocity", &vel, 0.1f, 1.0f, "%.2f")) {
      options.velocity = vel;
    }
    ImGui::SetNextItemWidth(170);
    if (ImGui::SliderFloat("acceleration", &acc, 0.1f, 1.0f, "%.2f")) {
      options.acceleration = acc;
    }
  }
  if (!online) {
    ImGui::TextColored(theme::AMBER, "move_group offline: no READY, ZERO, REST, OPEN, CLOSE");
  }
  ImGui::End();
}

namespace
{
ImVec4 phase_colour(const std::string & phase)
{
  static const std::pair<const char *, ImVec4> known[] = {
    {"search", theme::DIM}, {"approach", theme::CYAN}, {"refine", ImVec4(0.55f, 0.62f, 1.0f, 1.0f)},
    {"descend", theme::AMBER}, {"grasp", theme::ROSE}, {"verify", theme::DIM}, {"lift", theme::OK},
    {"carry", theme::CYAN}, {"release", theme::ROSE}, {"retreat", theme::OK}, {"setup", theme::DIM}};
  for (const auto & [name, c] : known) {
    if (phase.rfind(name, 0) == 0) {
      return c;
    }
  }
  static const ImVec4 cycle[] = {theme::CYAN, theme::AMBER, theme::ROSE, theme::OK, ImVec4(0.55f, 0.62f, 1.0f, 1.0f)};
  return cycle[std::hash<std::string>{}(phase) % 5];
}
}  // namespace

// The phases of one task as a bar: each phase's share of the task time, its name on hover.
void draw_phase_bar(const TaskLogEntry & e)
{
  const float w = ImGui::GetContentRegionAvail().x, h = ImGui::GetTextLineHeight() * 0.7f;
  const ImVec2 p0 = ImGui::GetCursorScreenPos();
  ImGui::Dummy(ImVec2(w, ImGui::GetTextLineHeight()));
  if (e.phases.empty() || e.duration <= 0.0) {
    return;
  }
  ImDrawList * dl = ImGui::GetWindowDrawList();
  const float y0 = p0.y + (ImGui::GetTextLineHeight() - h) / 2;
  const double total = std::max(e.duration, e.phases.back().second + 1e-3);
  const float mx = ImGui::GetIO().MousePos.x, my = ImGui::GetIO().MousePos.y;
  for (size_t k = 0; k < e.phases.size(); ++k) {
    const double a = e.phases[k].second, b = k + 1 < e.phases.size() ? e.phases[k + 1].second : total;
    const float x0 = p0.x + static_cast<float>(a / total) * w, x1 = p0.x + static_cast<float>(b / total) * w;
    ImVec4 c = phase_colour(e.phases[k].first);
    c.w = 0.85f;
    dl->AddRectFilled(ImVec2(x0, y0), ImVec2(std::max(x0 + 1.0f, x1 - 1.0f), y0 + h), ImGui::GetColorU32(c), 2.0f);
    if (mx >= x0 && mx < x1 && my >= p0.y && my < p0.y + ImGui::GetTextLineHeight() && ImGui::IsWindowHovered()) {
      ImGui::SetTooltip("%s: %.2f s (from +%.2f s)", e.phases[k].first.c_str(), b - a, a);
    }
  }
}

void draw_task_log(State & state, bool * open)
{
  if (!ImGui::Begin(WIN_TASK_LOG, open)) {
    ImGui::End();
    return;
  }
  std::deque<TaskLogEntry> log;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    log = state.task_log;
  }
  if (ImGui::SmallButton("clear")) {
    std::lock_guard<std::mutex> lock(state.mutex);
    state.task_log.clear();
  }
  if (ImGui::BeginTable("log", 5, ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingStretchProp)) {
    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableSetupColumn("TIME", ImGuiTableColumnFlags_WidthFixed, 80);
    ImGui::TableSetupColumn("TASK", ImGuiTableColumnFlags_WidthFixed, 130);
    ImGui::TableSetupColumn("RESULT");
    ImGui::TableSetupColumn("PHASES", ImGuiTableColumnFlags_WidthFixed, 150);
    ImGui::TableSetupColumn("TIME s", ImGuiTableColumnFlags_WidthFixed, 60);
    ImGui::TableHeadersRow();
    for (const auto & e : log) {
      ImGui::TableNextRow();
      ImGui::TableNextColumn();
      ImGui::TextColored(theme::DIM, "%s", e.clock.c_str());
      ImGui::TableNextColumn();
      ImGui::TextUnformatted(e.label.c_str());
      ImGui::TableNextColumn();
      ImGui::TextColored(e.ok ? theme::OK : theme::ALERT, "%s", e.result.c_str());
      if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {   // the whole message, and the phases
        ImGui::BeginTooltip();
        ImGui::PushTextWrapPos(ImGui::GetFontSize() * 40);
        ImGui::TextUnformatted(e.result.c_str());
        if (!e.details.empty()) {
          ImGui::TextColored(theme::DIM, "%s", e.details.c_str());
        }
        ImGui::PopTextWrapPos();
        ImGui::EndTooltip();
      }
      ImGui::TableNextColumn();
      draw_phase_bar(e);
      ImGui::TableNextColumn();
      ImGui::Text("%6.1f", e.duration);
    }
    ImGui::EndTable();
  }
  ImGui::End();
}

void draw_status_bar(State & state, TaskRunner & tasks, float height)
{
  const ImGuiViewport * vp = ImGui::GetMainViewport();
  ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x, vp->WorkPos.y + vp->WorkSize.y - height));
  ImGui::SetNextWindowSize(ImVec2(vp->WorkSize.x, height));
  ImGui::PushStyleColor(ImGuiCol_WindowBg, theme::BG);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10, 4));
  ImGui::Begin("##status", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoDocking |
    ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav);
  const double now = now_s();
  double hz, last, camera_hz, torque;
  std::string alert;   // shown here because this bar is always there, whatever panels are open
  TaskStatus task;
  TaskLogEntry done;
  bool have_done = false;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    torque = state.torque;
    hz = state.joint_states_rate.hz(now);
    last = state.joint_states_rate.last();
    camera_hz = std::max(state.feeds[FEED_WRIST].rate.hz(now), state.feeds[FEED_TOP].rate.hz(now));
    task = state.task;
    if (!state.task_log.empty()) {
      done = state.task_log.front();
      have_done = true;
    }
    if (!state.pick_node.dropped_cube.empty()) {
      const int k = cube_index(state.pick_node.dropped_cube);
      alert = "DROPPED " + (k >= 0 ? "K" + std::to_string(k) : state.pick_node.dropped_cube) +
        " (" + state.pick_node.dropped_phase + ")";
    } else if (state.camera_check.moved()) {
      alert = "TOP CAMERA MOVED?";
    }
  }
  const bool link = last >= 0 && now - last < STALE_S;
  const bool blink = static_cast<int>(now * 2) % 2 == 0;
  constexpr float GAP = 24.0f, STOP_W = 120.0f;

  ImGui::AlignTextToFramePadding();
  ImGui::TextColored(link ? theme::OK : (blink ? theme::ALERT : theme::DIM), link ? "LINK" : "NO LINK");
  ImGui::SameLine(0, GAP);
  char buf[64];
  snprintf(buf, sizeof(buf), "%.0f Hz", hz);
  label_value("JOINTS", buf, hz >= 90 ? theme::OK : hz > 0 ? theme::AMBER : theme::DIM);
  ImGui::SameLine(0, GAP);
  snprintf(buf, sizeof(buf), "%.0f fps", camera_hz);
  label_value("CAMERA", buf, camera_hz > 10 ? theme::OK : camera_hz > 0 ? theme::AMBER : theme::DIM);
  if (!std::isnan(torque)) {
    ImGui::SameLine(0, GAP);
    label_value("TORQUE", torque == 0.0 ? "OFF" : "ON", torque == 0.0 ? theme::AMBER : theme::OK);
  }
  const char * domain = std::getenv("ROS_DOMAIN_ID");
  if (domain && std::string(domain) != "0" && *domain) {   // not the real arm's domain
    ImGui::SameLine(0, GAP);
    label_value("DOMAIN", domain, theme::AMBER);
  }
  if (!alert.empty()) {
    ImGui::SameLine(0, GAP);
    ImGui::TextColored(blink ? theme::ALERT : theme::AMBER, "! %s", alert.c_str());
  }

  // the running task, or how the last one ended; cut where the clock begins
  const std::time_t wall = std::time(nullptr);
  std::strftime(buf, sizeof(buf), "%H:%M:%S", std::localtime(&wall));
  const float stop_x = ImGui::GetWindowWidth() - STOP_W - 10;
  const float clock_x = stop_x - ImGui::CalcTextSize(buf).x - GAP;
  if (task.running || have_done) {
    ImGui::SameLine(0, GAP);
    const ImVec2 at = ImGui::GetCursorScreenPos(), win = ImGui::GetWindowPos();
    ImGui::PushClipRect(at, ImVec2(win.x + clock_x - GAP, win.y + height), true);
    if (task.running) {
      ImGui::TextColored(blink ? theme::AMBER : theme::DIM, "*");
      ImGui::SameLine();
      ImGui::TextColored(theme::AMBER, "%s  %.0f s", task.label.c_str(), now - task.started);
      ImGui::SameLine();
      ImGui::TextColored(theme::DIM, "%s", (task.detail.empty() ? task.phase : task.detail).c_str());
    } else {
      ImGui::TextColored(done.ok ? theme::OK : theme::ALERT, "%s", done.label.c_str());
      ImGui::SameLine();
      ImGui::TextColored(theme::DIM, "%s", done.result.c_str());
    }
    ImGui::PopClipRect();
  }
  ImGui::SameLine(clock_x);
  ImGui::TextColored(theme::DIM, "%s", buf);
  ImGui::SameLine(stop_x);
  if (stop_button(ImVec2(STOP_W, 0))) {
    tasks.stop();
  }
  ImGui::End();
  ImGui::PopStyleVar(2);
  ImGui::PopStyleColor();
}

}  // namespace so101_dashboard
