#include "queue.hpp"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>

#include <imgui.h>

#include "pick_place_ui.hpp"
#include "tasks.hpp"
#include "theme.hpp"

namespace so101_dashboard
{

namespace
{

struct Queue
{
  std::vector<QueueStep> steps;
  bool running = false;
  size_t next = 0;           // the step to start next (or the one running while `awaiting`)
  bool awaiting = false;     // a step was started; wait for its task to finish
  uint64_t finished_at_start = 0;
  double started = 0.0;
  std::string message;
  bool message_ok = true;
};

Queue & queue()
{
  static Queue q;
  return q;
}

std::string queue_file()
{
  const char * home = std::getenv("HOME");
  return std::string(home ? home : ".") + "/.local/state/so101_dashboard/queue.txt";
}

std::string fmt_cm(float m)
{
  char buf[16];
  snprintf(buf, sizeof(buf), "%.1f", m * 100.0f);
  return buf;
}

int cube_number(const std::string & s)
{
  const std::string t = s.rfind("cube_", 0) == 0 ? s.substr(5) : (s.size() > 1 && (s[0] == 'K' || s[0] == 'k')) ?
    s.substr(1) : s;
  return std::stoi(t);
}

bool start_step(const QueueStep & s, TaskRunner & tasks)
{
  using K = QueueStep::Kind;
  switch (s.kind) {
    case K::Pick: return tasks.start_pick(s.cube);
    case K::Place: return tasks.start_place(s.x, s.y, s.yaw, -1);
    case K::Stack: return tasks.start_place(0.0, 0.0, NAN, s.cube);
    case K::Fast: return start_fast(tasks, s.cube, s.x, s.y);
    case K::Push: return start_push(tasks, s.cube, s.x, s.y);
    case K::Knock: return start_knock(tasks, s.cube, s.dir, s.top);
    case K::Look: return tasks.start_look();
  }
  return false;
}

}  // namespace

std::string QueueStep::text() const
{
  using K = QueueStep::Kind;
  switch (kind) {
    case K::Pick: return "pick " + std::to_string(cube);
    case K::Place: return "place " + fmt_cm(x) + " " + fmt_cm(y) + (std::isnan(yaw) ? "" : " " + fmt_cm(yaw / 100.0f));
    case K::Stack: return "stack " + std::to_string(cube);
    case K::Fast: return "fast " + std::to_string(cube) + " " + fmt_cm(x) + " " + fmt_cm(y);
    case K::Push: return "push " + std::to_string(cube) + " " + fmt_cm(x) + " " + fmt_cm(y);
    case K::Knock: return "knock " + std::to_string(cube) + " " + TOPPLE_DIRS[dir] + (top ? " top" : "");
    case K::Look: return "look";
  }
  return "";
}

bool parse_step(const std::string & line, QueueStep & out, std::string & why)
{
  std::istringstream in(line);
  std::string cmd;
  in >> cmd;
  std::vector<std::string> a;
  for (std::string w; in >> w;) {
    a.push_back(w);
  }
  using K = QueueStep::Kind;
  QueueStep s;
  try {
    if (cmd == "pick" && a.size() == 1) {
      s.kind = K::Pick;
      s.cube = cube_number(a[0]);
    } else if (cmd == "place" && (a.size() == 2 || a.size() == 3)) {
      s.kind = K::Place;
      s.x = std::stof(a[0]) / 100.0f;
      s.y = std::stof(a[1]) / 100.0f;
      s.yaw = a.size() == 3 ? std::stof(a[2]) : NAN;
    } else if ((cmd == "stack" || cmd == "on") && a.size() == 1) {
      s.kind = K::Stack;
      s.cube = cube_number(a[0]);
    } else if ((cmd == "fast" || cmd == "push") && a.size() == 3) {
      s.kind = cmd == "fast" ? K::Fast : K::Push;
      s.cube = cube_number(a[0]);
      s.x = std::stof(a[1]) / 100.0f;
      s.y = std::stof(a[2]) / 100.0f;
    } else if (cmd == "knock" && !a.empty() && a.size() <= 3) {
      s.kind = K::Knock;
      s.cube = cube_number(a[0]);
      for (size_t k = 1; k < a.size(); ++k) {
        if (a[k] == "top") {
          s.top = true;
          continue;
        }
        bool found = false;
        for (int d = 0; d < static_cast<int>(IM_ARRAYSIZE(TOPPLE_DIRS)); ++d) {
          if (a[k] == TOPPLE_DIRS[d]) {
            s.dir = d;
            found = true;
          }
        }
        if (!found) {
          why = "knock: direction is one of mid, out, in, left, right (and 'top')";
          return false;
        }
      }
    } else if (cmd == "look" && a.empty()) {
      s.kind = K::Look;
    } else {
      why = "pick N | place X Y [YAW] | stack N | fast N X Y | push N X Y | knock N [dir] [top] | look  (cm, deg)";
      return false;
    }
  } catch (const std::exception &) {
    why = "a number did not parse";
    return false;
  }
  out = s;
  return true;
}

void queue_add(const QueueStep & step)
{
  queue().steps.push_back(step);
}

void queue_start()
{
  Queue & q = queue();
  if (q.running || q.steps.empty()) {
    return;
  }
  if (q.next >= q.steps.size()) {
    q.next = 0;
  }
  q.running = true;
  q.awaiting = false;
  q.started = now_s();
  q.message.clear();
}

void run_queue(State & state, TaskRunner & tasks)
{
  Queue & q = queue();
  if (!q.running) {
    return;
  }
  bool running = false;
  uint64_t finished = 0;
  bool last_ok = true;
  std::string last_result;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    running = state.task.running;
    finished = state.tasks_finished;
    if (!state.task_log.empty()) {
      last_ok = state.task_log.front().ok;
      last_result = state.task_log.front().result;
    }
  }
  if (q.awaiting) {
    if (running || finished == q.finished_at_start) {
      return;
    }
    q.awaiting = false;
    if (!last_ok) {
      q.running = false;
      q.message_ok = false;
      q.message = "stopped at step " + std::to_string(q.next + 1) + " (" + q.steps[q.next].text() + "): " + last_result;
      return;
    }
    ++q.next;
  }
  if (running) {
    return;   // someone else's task: wait for it
  }
  if (q.next >= q.steps.size()) {
    q.running = false;
    q.message_ok = true;
    char buf[64];
    snprintf(buf, sizeof(buf), "done: %zu steps in %.1f s", q.steps.size(), now_s() - q.started);
    q.message = buf;
    return;
  }
  q.finished_at_start = finished;
  if (start_step(q.steps[q.next], tasks)) {
    q.awaiting = true;
  } else {
    q.running = false;
    q.message_ok = false;
    q.message = "step " + std::to_string(q.next + 1) + " (" + q.steps[q.next].text() +
      ") did not start (server offline, torque off, or the tool is missing)";
  }
}

void draw_queue(State & state, TaskRunner & tasks, bool * open)
{
  (void)tasks;
  if (!ImGui::Begin("QUEUE", open)) {
    ImGui::End();
    return;
  }
  Queue & q = queue();
  static char line[96] = "";
  static std::string parse_error;
  // controls
  ImGui::BeginDisabled(q.running || q.steps.empty());
  if (ImGui::Button(q.running ? "RUNNING" : q.next > 0 && q.next < q.steps.size() ? "RESUME" : "RUN", ImVec2(90, 0))) {
    queue_start();
  }
  ImGui::EndDisabled();
  if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
    ImGui::SetTooltip("run the steps in order; a failed step stops the queue (RESUME goes on from it)");
  }
  ImGui::SameLine();
  ImGui::BeginDisabled(!q.running);
  if (ImGui::Button("PAUSE", ImVec2(90, 0))) {
    q.running = false;   // the running step finishes; nothing new starts
    q.message = "paused after the running step";
    q.message_ok = true;
  }
  ImGui::EndDisabled();
  ImGui::SameLine();
  ImGui::BeginDisabled(q.running);
  if (ImGui::Button("CLEAR")) {
    q.steps.clear();
    q.next = 0;
    q.message.clear();
  }
  ImGui::SameLine();
  if (ImGui::Button("REWIND")) {
    q.next = 0;
  }
  ImGui::SameLine();
  if (ImGui::Button("save")) {
    std::ofstream f(queue_file());
    for (const auto & s : q.steps) {
      f << s.text() << "\n";
    }
    q.message = f ? "saved to " + queue_file() : "could not write " + queue_file();
    q.message_ok = static_cast<bool>(f);
  }
  ImGui::SameLine();
  if (ImGui::Button("load")) {
    std::ifstream f(queue_file());
    std::vector<QueueStep> steps;
    std::string l, why;
    int n = 0, bad = 0;
    while (std::getline(f, l)) {
      if (l.empty() || l[0] == '#') {
        continue;
      }
      QueueStep s;
      if (parse_step(l, s, why)) {
        steps.push_back(s);
        ++n;
      } else {
        ++bad;
      }
    }
    if (n > 0) {
      q.steps = steps;
      q.next = 0;
    }
    q.message = f.is_open() || n > 0 ? std::to_string(n) + " steps loaded" + (bad ? ", " + std::to_string(bad) +
      " lines skipped" : "") : "no " + queue_file();
    q.message_ok = bad == 0 && n > 0;
  }
  ImGui::EndDisabled();
  if (!q.message.empty()) {
    ImGui::TextColored(q.message_ok ? theme::DIM : theme::ALERT, "%s", q.message.c_str());
  }
  ImGui::Separator();
  // the steps
  int remove = -1, up = -1;
  for (size_t k = 0; k < q.steps.size(); ++k) {
    ImGui::PushID(static_cast<int>(k));
    const bool current = q.running && k == q.next;
    const bool done = k < q.next;
    ImGui::TextColored(current ? theme::CYAN : done ? theme::DIM : theme::TEXT, "%s%2zu  %s",
      current ? ">" : " ", k + 1, q.steps[k].text().c_str());
    if (!q.running) {
      const float right = ImGui::GetWindowContentRegionMax().x;
      ImGui::SameLine(right - 52);
      ImGui::BeginDisabled(k == 0);
      if (ImGui::SmallButton("^")) {
        up = static_cast<int>(k);
      }
      ImGui::EndDisabled();
      ImGui::SameLine(right - 24);
      if (ImGui::SmallButton("x")) {
        remove = static_cast<int>(k);
      }
    }
    ImGui::PopID();
  }
  if (up > 0) {
    std::swap(q.steps[up], q.steps[up - 1]);
  }
  if (remove >= 0) {
    q.steps.erase(q.steps.begin() + remove);
    if (q.next > static_cast<size_t>(remove)) {
      --q.next;
    }
  }
  // add a line
  ImGui::Separator();
  ImGui::SetNextItemWidth(-60);
  const bool enter = ImGui::InputTextWithHint("##add", "pick 52 | place 20 -18 | stack 57 | push 53 17 6 | knock 51 mid",
    line, sizeof(line), ImGuiInputTextFlags_EnterReturnsTrue);
  ImGui::SameLine();
  if ((ImGui::Button("add") || enter) && line[0]) {
    QueueStep s;
    std::string why;
    if (parse_step(line, s, why)) {
      q.steps.push_back(s);
      line[0] = 0;
      parse_error.clear();
    } else {
      parse_error = why;
    }
    ImGui::SetKeyboardFocusHere(-1);
  }
  if (!parse_error.empty()) {
    ImGui::TextColored(theme::AMBER, "%s", parse_error.c_str());
  }
  // the last table click (nothing selected, or the target of PUSH / FAST): one click adds a place there
  float cx = 0, cy = 0;
  bool have = false;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    const CubeSelection & sel = state.selection;
    if (sel.has_goal) {
      cx = sel.goal_x; cy = sel.goal_y; have = true;
    } else if (sel.has_target) {
      cx = sel.x; cy = sel.y; have = true;
    } else if (sel.has_click) {
      cx = sel.cx; cy = sel.cy; have = true;
    }
  }
  if (have) {
    ImGui::TextColored(theme::DIM, "table click %.1f, %.1f cm", cx * 100.0f, cy * 100.0f);
    ImGui::SameLine();
    if (ImGui::SmallButton("+ place there")) {
      QueueStep s;
      s.kind = QueueStep::Kind::Place;
      s.x = cx;
      s.y = cy;
      q.steps.push_back(s);
    }
  } else {
    ImGui::TextColored(theme::DIM, "click the table in the 3D view: its point shows here");
  }
  ImGui::End();
}

}  // namespace so101_dashboard
