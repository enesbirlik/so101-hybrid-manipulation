#include "pick_place_ui.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <vector>

#include <ament_index_cpp/get_package_prefix.hpp>
#include <imgui.h>

#include "queue.hpp"
#include "tasks.hpp"
#include "theme.hpp"

namespace so101_dashboard
{

namespace
{

// A tooltip that also shows over a disabled button (why it is disabled).
void tooltip(const char * text)
{
  if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled | ImGuiHoveredFlags_DelayShort)) {
    ImGui::SetTooltip("%s", text);
  }
}

// Why a pick/place button is disabled, or nullptr.
const char * blocked(const CubeUi & ui, bool server_online, const char * server)
{
  static std::string why;
  if (ui.running) {
    return "a task is running";
  }
  if (ui.limp) {
    return "the torque is off";
  }
  if (!server_online) {
    why = std::string(server) + " is offline: start so101_manipulation's pick_place.launch.py";
    return why.c_str();
  }
  if (ui.node_busy) {
    return "the pick node is busy";
  }
  return nullptr;
}

void push_button_colour(const ImVec4 & c)
{
  ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(c.x, c.y, c.z, 0.22f));
  ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(c.x, c.y, c.z, 0.45f));
  ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(c.x, c.y, c.z, 0.7f));
  ImGui::PushStyleColor(ImGuiCol_Border, c);
}

}  // namespace

CubeUi cube_ui(State & state, TaskRunner & tasks)
{
  CubeUi ui;
  ui.pick_online = tasks.pick_online();
  ui.place_online = tasks.place_online();
  ui.look_online = tasks.look_online();
  std::lock_guard<std::mutex> lock(state.mutex);
  ui.running = state.task.running;
  ui.limp = state.torque == 0.0;
  ui.node_state = state.pick_node.received >= 0;
  ui.node_busy = ui.node_state && state.pick_node.busy && !state.task.running;
  ui.holding = state.holding;
  ui.held = cube_index(state.holding.cube);
  ui.sel = state.selection;
  ui.reach = state.reach;
  if (ui.sel.cube >= 0) {
    const auto m = state.cubes.find(ui.sel.cube);
    const auto t = state.tracked.find(ui.sel.cube);
    if (m != state.cubes.end() && m->second.frame == "base_link") {
      ui.selected_seen = true;
      ui.selected_x = m->second.position[0];
      ui.selected_y = m->second.position[1];
    } else if (t != state.tracked.end()) {
      ui.selected_seen = true;
      ui.selected_x = t->second.position[0];
      ui.selected_y = t->second.position[1];
    }
  }
  return ui;
}

bool holding(const CubeUi & ui)
{
  return !ui.holding.cube.empty();
}

std::string held_name(const CubeUi & ui)
{
  return ui.held >= 0 ? "K" + std::to_string(ui.held) : "the cube";
}

bool has_place_band(const ReachTable & table)
{
  for (const ReachRow & r : table.rows) {
    if (std::isfinite(r.place_near) && std::isfinite(r.place_far)) {
      return true;
    }
  }
  return false;
}

bool reach_band(const ReachTable & table, float pan_deg, Reach kind, float & near, float & far)
{
  if (kind == Reach::Place && !has_place_band(table)) {
    kind = Reach::SomeYaw;   // older table: the pick band, as before
  }
  if (table.rows.empty()) {
    near = REACH_MIN_M;
    far = REACH_MAX_M;
    return true;
  }
  const auto & rows = table.rows;
  if (pan_deg < rows.front().pan_deg - 1e-3f || pan_deg > rows.back().pan_deg + 1e-3f) {
    return false;
  }
  size_t i = 0;
  while (i + 2 < rows.size() && pan_deg > rows[i + 1].pan_deg) {
    ++i;
  }
  const ReachRow & a = rows[i];
  const ReachRow & b = rows.size() > 1 ? rows[i + 1] : rows[i];
  const float span = b.pan_deg - a.pan_deg;
  const float t = span > 1e-6f ? std::clamp((pan_deg - a.pan_deg) / span, 0.0f, 1.0f) : 0.0f;
  const auto pick = [kind](const ReachRow & r, float & n, float & f) {
      n = kind == Reach::EveryYaw ? r.near_all : kind == Reach::Place ? r.place_near : r.near;
      f = kind == Reach::EveryYaw ? r.far_all : kind == Reach::Place ? r.place_far : r.far;
    };
  float an, af, bn, bf;
  pick(a, an, af);
  pick(b, bn, bf);
  // NaN on one side: no band there (it does not fade in between pans)
  if (!std::isfinite(an) || !std::isfinite(af) || !std::isfinite(bn) || !std::isfinite(bf)) {
    return false;
  }
  near = an + (bn - an) * t;
  far = af + (bf - af) * t;
  return far > near;
}

std::string reach_problem(const ReachTable & table, float x, float y, bool place)
{
  const float r = std::hypot(x, y);
  const float pan = std::atan2(y, x) * 180.0f / static_cast<float>(M_PI);
  float near = 0.0f, far = 0.0f;
  const bool place_band = place && has_place_band(table);
  const bool band = reach_band(table, pan, place ? Reach::Place : Reach::SomeYaw, near, far);
  if (band && r >= near && r <= far) {
    return "";
  }
  char buf[160];
  if (!band) {
    snprintf(buf, sizeof(buf), "out of reach: nothing reaches at %.0f deg pan (the reach table covers %.0f..%.0f deg)",
      pan, table.rows.front().pan_deg, table.rows.back().pan_deg);
  } else {
    snprintf(buf, sizeof(buf), "out of reach: %.1f cm from the base axis (%s %.0f-%.0f cm at this pan%s)", r * 100.0f,
      place_band ? "a held cube goes down at" : "picks reach", near * 100.0f, far * 100.0f,
      table.rows.empty() ? ", fixed ring" : "");
  }
  return buf;
}

SceneHit pick_scene(const Ray & ray, const std::vector<PickBox> & boxes, float table_z)
{
  SceneHit out;
  float nearest = 1e9f;
  for (const PickBox & b : boxes) {
    // in the cube's own frame, the box enlarged a little: they are small on screen
    const float cs = std::cos(-b.yaw), sn = std::sin(-b.yaw);
    const auto to_cube = [&](Vector3 v) {return Vector3{cs * v.x - sn * v.y, sn * v.x + cs * v.y, v.z};};
    const Vector3 & o = ray.position;
    const Ray local{to_cube(Vector3{o.x - b.position[0], o.y - b.position[1], o.z - b.position[2]}),
      to_cube(ray.direction)};
    const float h = b.edge * 0.5f * 1.3f;
    const RayCollision hit = GetRayCollisionBox(local, BoundingBox{Vector3{-h, -h, -h}, Vector3{h, h, h}});
    if (hit.hit && hit.distance < nearest) {
      nearest = hit.distance;
      out.cube = b.index;
      out.cube_x = b.position[0];
      out.cube_y = b.position[1];
    }
  }
  if (std::abs(ray.direction.z) > 1e-6f) {
    const float t = (table_z - ray.position.z) / ray.direction.z;
    if (t > 0 && t < nearest) {   // a cube nearer than the table point behind it wins
      out.cube = -1;
      out.table = true;
      out.x = ray.position.x + t * ray.direction.x;
      out.y = ray.position.y + t * ray.direction.y;
    }
  }
  return out;
}

std::string select_at(State & state, const SceneHit & hit)
{
  std::lock_guard<std::mutex> lock(state.mutex);
  CubeSelection & sel = state.selection;
  const bool holding = !state.holding.cube.empty();
  const int held = cube_index(state.holding.cube);
  char buf[160];
  sel.message.clear();
  if (!holding) {
    if (hit.cube >= 0) {
      if (hit.cube != sel.cube) {
        sel.fast_target = false;
      }
      sel.cube = hit.cube;
      snprintf(buf, sizeof(buf), "selected K%d", hit.cube);
    } else if (hit.table && sel.fast && sel.cube >= 0) {
      // fast move: where the selected cube goes
      const std::string problem = reach_problem(state.reach, hit.x, hit.y, true);
      if (!problem.empty()) {
        sel.message = problem;
        sel.message_at = now_s();
        return "refused: " + problem;
      }
      sel.fast_target = true;
      sel.fx = hit.x;
      sel.fy = hit.y;
      snprintf(buf, sizeof(buf), "fast target %.1f, %.1f cm", hit.x * 100.0f, hit.y * 100.0f);
    } else {
      sel.cube = -1;
      sel.fast_target = false;
      if (hit.table) {
        sel.has_click = true;
        sel.cx = hit.x;
        sel.cy = hit.y;
      }
      snprintf(buf, sizeof(buf), "deselected");
    }
    return buf;
  }
  if (hit.cube >= 0) {
    if (hit.cube == held) {
      sel.message = "K" + std::to_string(held) + " is the held cube";
    } else {
      // the held cube goes down on top of it: the same place band as a place on the table
      // (2026-11-24: a stack on a cube at 38 cm was offered and the pick node refused it)
      const std::string problem = reach_problem(state.reach, hit.cube_x, hit.cube_y, true);
      sel.has_target = false;
      if (!problem.empty()) {
        sel.stack_on = -1;
        sel.message = "cannot stack on K" + std::to_string(hit.cube) + ": " + problem;
        return sel.message;
      }
      sel.stack_on = hit.cube;
      snprintf(buf, sizeof(buf), "stack target K%d", hit.cube);
      return buf;
    }
  } else if (hit.table) {
    const std::string problem = reach_problem(state.reach, hit.x, hit.y, true);
    if (problem.empty()) {
      sel.has_target = true;
      sel.x = hit.x;
      sel.y = hit.y;
      sel.stack_on = -1;
      snprintf(buf, sizeof(buf), "place target %.1f, %.1f cm", hit.x * 100.0f, hit.y * 100.0f);
      return buf;
    }
    sel.message = problem;
    sel.has_target = false;
    sel.stack_on = -1;
  } else {
    sel.has_target = false;
    sel.stack_on = -1;
    return "target cleared";
  }
  sel.message_at = now_s();
  return "refused: " + sel.message;
}

bool pick_selected(State & state, TaskRunner & tasks)
{
  const CubeUi ui = cube_ui(state, tasks);
  if (ui.sel.cube < 0 || holding(ui) || blocked(ui, ui.pick_online, "/pick_cube")) {
    return false;
  }
  return tasks.start_pick(ui.sel.cube);
}

bool place_at_target(State & state, TaskRunner & tasks)
{
  const CubeUi ui = cube_ui(state, tasks);
  if (!holding(ui) || !ui.sel.has_target || !reach_problem(ui.reach, ui.sel.x, ui.sel.y, true).empty() ||
    blocked(ui, ui.place_online, "/place_cube"))
  {
    return false;
  }
  return tasks.start_place(ui.sel.x, ui.sel.y, ui.sel.any_yaw ? NAN : ui.sel.yaw_deg, -1);
}

bool stack_on_target(State & state, TaskRunner & tasks)
{
  const CubeUi ui = cube_ui(state, tasks);
  if (!holding(ui) || ui.sel.stack_on < 0 || ui.sel.stack_on == ui.held ||
    blocked(ui, ui.place_online, "/place_cube"))
  {
    return false;
  }
  return tasks.start_place(0.0, 0.0, NAN, ui.sel.stack_on);   // the lower cube sets the yaw
}

namespace
{
std::string manipulation_tool(const char * name)
{
  try {
    return ament_index_cpp::get_package_prefix("so101_manipulation") + "/lib/so101_manipulation/" + name;
  } catch (const std::exception &) {
    return "";
  }
}

// Why the helper scripts cannot run now (they move the arm next to the pick node), or nullptr.
const char * script_blocked(const CubeUi & ui)
{
  if (ui.running) {
    return "a task is running";
  }
  if (ui.limp) {
    return "the torque is off";
  }
  if (ui.node_busy) {
    return "the pick node is busy";
  }
  if (holding(ui)) {
    return "a cube is held: place it first";
  }
  return nullptr;
}

std::string cm(float m)
{
  char buf[16];
  snprintf(buf, sizeof(buf), "%.1f", m * 100.0f);
  return buf;
}

// FAST MOVE and KNOCK OVER for the selected cube (nothing held)
void draw_helper_commands(State & state, TaskRunner & tasks, const CubeUi & ui)
{
  const char * why = script_blocked(ui);
  char label[64];
  ImGui::Spacing();
  CubeSelection sel = ui.sel;
  bool changed = ImGui::Checkbox("fast move / push", &sel.fast);
  tooltip("so101_fast_pick: the cube to a table point in about 3 s, in one motion.\n"
    "No close-up, no hover trim, no contact watch, no clutter check: a clear table only.\n"
    "PUSH slides it there over the table instead, not gripped, around other cubes (so101_push).\n"
    "Tick, then click the table where the cube should go.");
  if (sel.fast) {
    ImGui::SameLine();
    if (!sel.fast_target) {
      ImGui::TextColored(theme::DIM, "click the table: target");
    } else {
      snprintf(label, sizeof(label), "FAST K%d -> %s, %s", sel.cube, cm(sel.fx).c_str(), cm(sel.fy).c_str());
      push_button_colour(theme::ROSE);
      ImGui::BeginDisabled(why != nullptr);
      if (ImGui::Button(label, ImVec2(0, 0))) {
        fast_move_selected(state, tasks);
      }
      ImGui::EndDisabled();
      ImGui::PopStyleColor(4);
      tooltip(why ? why : "LOOK, then pick and place in one ~3 s chain; a skewed grip is put back and retried");
      ImGui::SameLine();
      if (ImGui::SmallButton("+Q##fast")) {
        QueueStep s;
        s.kind = QueueStep::Kind::Fast;
        s.cube = sel.cube;
        s.x = sel.fx;
        s.y = sel.fy;
        queue_add(s);
      }
      snprintf(label, sizeof(label), "PUSH K%d -> %s, %s", sel.cube, cm(sel.fx).c_str(), cm(sel.fy).c_str());
      push_button_colour(theme::AMBER);
      ImGui::BeginDisabled(why != nullptr);
      if (ImGui::Button(label, ImVec2(0, 0))) {
        push_selected(state, tasks);
      }
      ImGui::EndDisabled();
      ImGui::PopStyleColor(4);
      tooltip(why ? why : "so101_push: the nearly closed jaws stand behind the cube and slide it there, then the camera\n"
        "checks and a short push corrects (~15-30 s). Flat things on the table are not seen: keep them off the way.");
      ImGui::SameLine();
      if (ImGui::SmallButton("+Q##push")) {
        QueueStep s;
        s.kind = QueueStep::Kind::Push;
        s.cube = sel.cube;
        s.x = sel.fx;
        s.y = sel.fy;
        queue_add(s);
      }
    }
  }
  // knock over
  push_button_colour(theme::AMBER);
  ImGui::BeginDisabled(why != nullptr);
  if (ImGui::Button("KNOCK OVER", ImVec2(118, 0))) {
    knock_over_selected(state, tasks);
  }
  ImGui::EndDisabled();
  ImGui::PopStyleColor(4);
  bool knock_hovered = ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled);
  tooltip(why ? why : "so101_topple: sweep the closed jaws through the stack that holds this cube, every level\n"
    "from the top down, and again for what still stands. 'top only' on a single cube nudges it\n"
    "out of a cluster. mid = sideways toward the middle of the table (cubes stay in reach)");
  ImGui::SameLine();
  ImGui::SetNextItemWidth(70);
  changed |= ImGui::Combo("##dir", &sel.topple_dir, TOPPLE_DIRS, IM_ARRAYSIZE(TOPPLE_DIRS));
  knock_hovered |= ImGui::IsItemHovered() || ImGui::IsItemActive();
  ImGui::SameLine();
  changed |= ImGui::Checkbox("top only", &sel.topple_top_only);
  knock_hovered |= ImGui::IsItemHovered();
  ImGui::SameLine();
  if (ImGui::SmallButton("+Q##knock")) {
    QueueStep s;
    s.kind = QueueStep::Kind::Knock;
    s.cube = sel.cube;
    s.dir = sel.topple_dir;
    s.top = sel.topple_top_only;
    queue_add(s);
  }
  knock_hovered |= ImGui::IsItemHovered();
  if (knock_hovered) {
    std::lock_guard<std::mutex> lock(state.mutex);
    state.selection.knock_hover_at = now_s();
  }
  if (changed) {
    std::lock_guard<std::mutex> lock(state.mutex);
    state.selection.fast = sel.fast;
    if (!sel.fast) {
      state.selection.fast_target = false;
    }
    state.selection.topple_dir = sel.topple_dir;
    state.selection.topple_top_only = sel.topple_top_only;
  }
}
}  // namespace

void topple_direction(float x, float y, int dir, float & dx, float & dy)
{
  const float r = std::max(1e-6f, std::hypot(x, y));
  const float rx = x / r, ry = y / r, sx = -ry, sy = rx;   // radial, and +90 deg (the arm's left)
  const std::string d = TOPPLE_DIRS[std::clamp(dir, 0, static_cast<int>(IM_ARRAYSIZE(TOPPLE_DIRS)) - 1)];
  if (d == "out") {dx = rx; dy = ry;} else if (d == "in") {dx = -rx; dy = -ry;} else if (d == "left") {
    dx = sx; dy = sy;
  } else if (d == "right") {dx = -sx; dy = -sy;} else if (y < 0) {dx = sx; dy = sy;} else {dx = -sx; dy = -sy;}
}

int pick_clearance(float nearest_cm)
{
  return nearest_cm >= 6.0f ? 2 : nearest_cm >= 4.0f ? 1 : 0;
}

bool start_fast(TaskRunner & tasks, int cube, float x, float y)
{
  const std::string tool = manipulation_tool("so101_fast_pick");
  return !tool.empty() && tasks.start_process("FAST K" + std::to_string(cube), {tool, std::to_string(cube), cm(x), cm(y)});
}

bool start_push(TaskRunner & tasks, int cube, float x, float y)
{
  const std::string tool = manipulation_tool("so101_push");
  return !tool.empty() && tasks.start_process("PUSH K" + std::to_string(cube), {tool, std::to_string(cube), cm(x), cm(y)});
}

bool start_show(TaskRunner & tasks)
{
  static const std::string script =
    ament_index_cpp::get_package_prefix("so101_bringup") + "/lib/so101_bringup/so101_showcase.py";
  return tasks.start_process("SHOW", {script, "--go", "--loops", "2", "--scale", "1.05"});
}

bool start_knock(TaskRunner & tasks, int cube, int dir, bool top_only)
{
  const std::string tool = manipulation_tool("so101_topple");
  if (tool.empty()) {
    return false;
  }
  const int d = std::clamp(dir, 0, static_cast<int>(IM_ARRAYSIZE(TOPPLE_DIRS)) - 1);
  std::vector<std::string> argv{tool, std::to_string(cube), "--dir", TOPPLE_DIRS[d]};
  if (top_only) {
    argv.insert(argv.end(), {"--levels", "top"});
  }
  return tasks.start_process(std::string(top_only ? "NUDGE K" : "KNOCK OVER K") + std::to_string(cube), argv);
}

bool fast_move_selected(State & state, TaskRunner & tasks)
{
  const CubeUi ui = cube_ui(state, tasks);
  if (ui.sel.cube < 0 || !ui.sel.fast || !ui.sel.fast_target || script_blocked(ui)) {
    return false;
  }
  return start_fast(tasks, ui.sel.cube, ui.sel.fx, ui.sel.fy);
}

bool push_selected(State & state, TaskRunner & tasks)
{
  const CubeUi ui = cube_ui(state, tasks);
  if (ui.sel.cube < 0 || !ui.sel.fast || !ui.sel.fast_target || script_blocked(ui)) {
    return false;
  }
  return start_push(tasks, ui.sel.cube, ui.sel.fx, ui.sel.fy);
}

bool knock_over_selected(State & state, TaskRunner & tasks)
{
  const CubeUi ui = cube_ui(state, tasks);
  if (ui.sel.cube < 0 || script_blocked(ui)) {
    return false;
  }
  return start_knock(tasks, ui.sel.cube, ui.sel.topple_dir, ui.sel.topple_top_only);
}

void draw_cube_actions(State & state, TaskRunner & tasks, const CubeUi & ui, const char * id)
{
  ImGui::PushID(id);
  char label[64];
  if (!holding(ui)) {
    if (ui.sel.cube < 0) {
      ImGui::TextColored(theme::DIM, "click a cube in the 3D view to select it");
      ImGui::PopID();
      return;
    }
    const char * why = blocked(ui, ui.pick_online, "/pick_cube");
    snprintf(label, sizeof(label), "PICK K%d", ui.sel.cube);
    push_button_colour(theme::CYAN);
    ImGui::BeginDisabled(why != nullptr);
    if (ImGui::Button(label, ImVec2(150, 34))) {
      pick_selected(state, tasks);
    }
    ImGui::EndDisabled();
    ImGui::PopStyleColor(4);
    tooltip(why ? why : "find the cube with the wrist camera, grasp it from above (/pick_cube); STOP cancels");
    ImGui::SameLine();
    if (ImGui::SmallButton("+Q##pick")) {
      QueueStep s;
      s.kind = QueueStep::Kind::Pick;
      s.cube = ui.sel.cube;
      queue_add(s);
    }
    tooltip("add 'pick' for this cube to the QUEUE (F7)");
    if (ui.selected_seen && !reach_problem(ui.reach, ui.selected_x, ui.selected_y).empty()) {
      ImGui::TextColored(theme::AMBER, "outside the reach band: the pick may fail");
    }
    draw_helper_commands(state, tasks, ui);
    ImGui::PopID();
    return;
  }

  const char * why = blocked(ui, ui.place_online, "/place_cube");
  if (ui.sel.stack_on >= 0) {
    snprintf(label, sizeof(label), "STACK ON K%d", ui.sel.stack_on);
    push_button_colour(theme::AMBER);
    ImGui::BeginDisabled(why != nullptr);
    if (ImGui::Button(label, ImVec2(260, 34))) {
      stack_on_target(state, tasks);
    }
    ImGui::EndDisabled();
    ImGui::PopStyleColor(4);
    ImGui::SameLine();
    if (ImGui::SmallButton("+Q##stack")) {
      QueueStep s;
      s.kind = QueueStep::Kind::Stack;
      s.cube = ui.sel.stack_on;
      queue_add(s);
    }
    tooltip(why ? why : "put the held cube on top of this one (/place_cube on_cube_id); the hand leaves the\n"
      "third level with the jaws wide open and a small lean (3-level towers built on the real arm)");
  } else if (ui.sel.has_target) {
    snprintf(label, sizeof(label), "PLACE HERE (%.1f, %.1f) cm", ui.sel.x * 100.0f, ui.sel.y * 100.0f);
    push_button_colour(theme::OK);
    ImGui::BeginDisabled(why != nullptr);
    if (ImGui::Button(label, ImVec2(260, 34))) {
      place_at_target(state, tasks);
    }
    ImGui::EndDisabled();
    ImGui::PopStyleColor(4);
    ImGui::SameLine();
    if (ImGui::SmallButton("+Q##place")) {
      QueueStep s;
      s.kind = QueueStep::Kind::Place;
      s.x = ui.sel.x;
      s.y = ui.sel.y;
      s.yaw = ui.sel.any_yaw ? NAN : ui.sel.yaw_deg;
      queue_add(s);
    }
    tooltip(why ? why : "put the held cube down here (/place_cube); STOP cancels");
  } else {
    ImGui::TextColored(theme::DIM, "click the table inside the green ring to put %s down,\n"
      "or another cube to stack on it", held_name(ui).c_str());
    ImGui::PopID();
    return;
  }
  if (ui.sel.stack_on >= 0) {   // a stacked cube takes the lower cube's yaw (pick node)
    ImGui::TextColored(theme::DIM, "yaw: that of K%d", ui.sel.stack_on);
    ImGui::PopID();
    return;
  }
  // the cube's yaw on the table
  CubeSelection sel = ui.sel;
  bool changed = ImGui::Checkbox("any yaw", &sel.any_yaw);
  tooltip("let the pick node choose the yaw with the smallest wrist roll change");
  if (!sel.any_yaw) {
    ImGui::SameLine();
    ImGui::SetNextItemWidth(150);
    changed |= ImGui::SliderFloat("yaw", &sel.yaw_deg, -45.0f, 45.0f, "%.0f deg");
  }
  if (changed) {
    std::lock_guard<std::mutex> lock(state.mutex);
    state.selection.any_yaw = sel.any_yaw;
    state.selection.yaw_deg = sel.yaw_deg;
  }
  ImGui::PopID();
}

void draw_cube_section(State & state, TaskRunner & tasks)
{
  const CubeUi ui = cube_ui(state, tasks);
  ImGui::SeparatorText("CUBES");

  // pick node availability
  ImGui::TextColored(theme::DIM, "PICK NODE");
  ImGui::SameLine();
  if (ui.pick_online && ui.place_online) {
    ImGui::TextColored(theme::OK, "online");
  } else if (ui.pick_online || ui.place_online) {
    ImGui::TextColored(theme::AMBER, "%s only", ui.pick_online ? "/pick_cube" : "/place_cube");
  } else {
    ImGui::TextColored(theme::DIM, "offline");
  }
  tooltip("so101_manipulation's action servers /pick_cube and /place_cube\n"
    "(ros2 launch so101_manipulation pick_place.launch.py)");
  if (ui.node_state) {
    ImGui::SameLine();
    ImGui::TextColored(ui.node_busy ? theme::AMBER : theme::DIM, ui.node_busy ? " busy" : " idle");
  }

  // which camera the cubes come from, and how well the top camera agrees with the arm
  {
    CameraCheck check;
    bool top, any;
    std::string dropped, dropped_phase;
    {
      std::lock_guard<std::mutex> lock(state.mutex);
      check = state.camera_check;
      top = state.cubes_from_top;
      any = !state.tracked.empty() || !state.cubes.empty();
      dropped = state.pick_node.dropped_cube;
      dropped_phase = state.pick_node.dropped_phase;
    }
    if (any) {
      ImGui::TextColored(theme::DIM, "SEEN BY  ");
      ImGui::SameLine();
      ImGui::TextColored(theme::TEXT, "%s", top ? "top camera" : "wrist camera");
      float dx = 0.0f, dy = 0.0f;
      if (top && check.mean(dx, dy)) {
        ImGui::SameLine();
        ImGui::TextColored(check.moved() ? theme::ALERT : theme::DIM, "(%+.0f, %+.0f mm from the arm)", dx * 1000, dy * 1000);
        tooltip("where the camera reads a cube minus where the arm put it, mean of the last places (up to 3)");
      }
    }
    if (check.moved()) {
      ImGui::PushStyleColor(ImGuiCol_Text, theme::ALERT);
      ImGui::TextWrapped("TOP CAMERA MOVED? It disagrees with the arm: calibrate it again (top_camera_held_calib.py)");
      ImGui::PopStyleColor();
    }
    if (!dropped.empty()) {
      const int k = cube_index(dropped);
      ImGui::PushStyleColor(ImGuiCol_Text, theme::ALERT);
      ImGui::TextWrapped("DROPPED %s (%s): pick it again", k >= 0 ? ("K" + std::to_string(k)).c_str() : dropped.c_str(),
        dropped_phase.c_str());
      ImGui::PopStyleColor();
    }
  }

  // held cube
  ImGui::TextColored(theme::DIM, "HOLDING  ");
  ImGui::SameLine();
  if (holding(ui)) {
    if (ui.held >= 0) {
      ImGui::TextColored(theme::AMBER, "K%d", ui.held);
    } else {
      ImGui::TextColored(theme::AMBER, "%s", ui.holding.cube.c_str());
    }
    ImGui::SameLine();
    ImGui::TextColored(theme::DIM, "%s(%s)", ui.holding.uncertain ? "maybe " : "", ui.holding.source.c_str());
    if (!ui.node_state) {
      ImGui::SameLine();
      if (ImGui::SmallButton("forget")) {
        tasks.forget_holding();
      }
      tooltip("the dashboard forgets the held cube (nothing moves): after the cube was taken out by hand");
    }
  } else {
    ImGui::TextColored(theme::DIM, "nothing");
  }

  draw_cube_actions(state, tasks, ui, "tasks");

  // fast move calibration: the arm's static error over the table, used by FAST
  {
    const char * why = script_blocked(ui);
    ImGui::BeginDisabled(why != nullptr);
    if (ImGui::Button("CALIBRATE FAST", ImVec2(150, 0))) {
      const std::string tool = manipulation_tool("so101_fast_pick");
      if (!tool.empty()) {
        tasks.start_process("CALIBRATE FAST", {tool, "--calibrate"});
      }
    }
    ImGui::EndDisabled();
    tooltip(why ? why : "so101_fast_pick --calibrate: the hand stops 5 cm over 12 table points (about 1 min)\n"
      "and the static error of every joint is saved; FAST adds it to its commands, like the pick\n"
      "node's hover trim. Run it again after the gains or the friction offset change");
    ImGui::SameLine();
  }
  // look at the table
  const bool look_ok = ui.look_online && !ui.running && !ui.limp;
  ImGui::BeginDisabled(!look_ok);
  if (ImGui::Button("LOOK", ImVec2(118, 0))) {
    tasks.start_look();
  }
  ImGui::EndDisabled();
  tooltip(!ui.look_online ? "no /cube_pick_place/overview service (this pick node does not offer it)" :
    ui.running ? "a task is running" : ui.limp ? "the torque is off" :
    "the arm to a pose where the wrist camera sees the table (/cube_pick_place/overview)");
}

}  // namespace so101_dashboard
