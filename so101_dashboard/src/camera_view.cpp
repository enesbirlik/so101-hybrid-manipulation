#include "camera_view.hpp"

#include <algorithm>
#include <cmath>
#include <deque>
#include <iterator>
#include <map>
#include <mutex>
#include <vector>

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <tf2/exceptions.h>

#include <imgui.h>
#include <raymath.h>
#include <rlImGui.h>

#include "panels.hpp"
#include "pick_place_ui.hpp"
#include "queue.hpp"
#include "theme.hpp"

namespace
{
// A point in the camera's optical frame -> pixel, equidistant (OpenCV fisheye) model; false behind it.
bool project_fisheye(const so101_dashboard::CameraModel & c, double x, double y, double z, double & u, double & v)
{
  if (z <= 1e-4) {
    return false;
  }
  const double a = x / z, b = y / z, r = std::hypot(a, b);
  const double th = std::atan(r), t2 = th * th;
  const double thd = th * (1 + c.d[0] * t2 + c.d[1] * t2 * t2 + c.d[2] * t2 * t2 * t2 + c.d[3] * t2 * t2 * t2 * t2);
  const double s = r > 1e-9 ? thd / r : 1.0;
  u = c.fx * a * s + c.cx;
  v = c.fy * b * s + c.cy;
  return true;
}
}  // namespace

namespace so101_dashboard
{

namespace
{

constexpr double STALE_S = 1.0;

// Viewfinder corners around the image.
void brackets(ImDrawList * dl, ImVec2 a, ImVec2 b, ImU32 colour)
{
  const float l = std::min(b.x - a.x, b.y - a.y) * 0.08f;
  dl->AddLine(a, ImVec2(a.x + l, a.y), colour, 2.0f);
  dl->AddLine(a, ImVec2(a.x, a.y + l), colour, 2.0f);
  dl->AddLine(ImVec2(b.x, a.y), ImVec2(b.x - l, a.y), colour, 2.0f);
  dl->AddLine(ImVec2(b.x, a.y), ImVec2(b.x, a.y + l), colour, 2.0f);
  dl->AddLine(ImVec2(a.x, b.y), ImVec2(a.x + l, b.y), colour, 2.0f);
  dl->AddLine(ImVec2(a.x, b.y), ImVec2(a.x, b.y - l), colour, 2.0f);
  dl->AddLine(b, ImVec2(b.x - l, b.y), colour, 2.0f);
  dl->AddLine(b, ImVec2(b.x, b.y - l), colour, 2.0f);
}

}  // namespace

CameraView::~CameraView()
{
  if (texture_.id != 0) {
    UnloadTexture(texture_);
  }
}

void CameraView::upload(const CameraFrame & frame)
{
  if (texture_.id == 0 || texture_.width != frame.width || texture_.height != frame.height) {
    if (texture_.id != 0) {
      UnloadTexture(texture_);
    }
    Image image{const_cast<uint8_t *>(frame.rgb.data()), frame.width, frame.height, 1,
      PIXELFORMAT_UNCOMPRESSED_R8G8B8};
    texture_ = LoadTextureFromImage(image);
    SetTextureFilter(texture_, TEXTURE_FILTER_BILINEAR);
  } else {
    UpdateTexture(texture_, frame.rgb.data());
  }
  version_ = frame.version;
}

void CameraView::wrist_overlay(State & state, ImVec2 a, float scale, bool clicked)
{
  ImDrawList * dl = ImGui::GetWindowDrawList();
  const ImVec2 mouse = ImGui::GetIO().MousePos;
  const double now = now_s();
  // the cubes, put into the image (wrist camera): click one to select it, the selected one ringed
  CameraModel cam;
  std::map<int, TrackedCube> tracked;
  int selected = -1;
  bool holding = false;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    cam = state.camera_models[FEED_WRIST];
    tracked = state.tracked;
    selected = state.selection.cube;
    holding = !state.holding.cube.empty();
  }
  if (cam.valid && state.tf != nullptr && texture_.width > 0) {
    std::map<int, ImVec2> at;   // screen points
    try {
      const auto tf = state.tf->lookupTransform(cam.frame, "base_link", tf2::TimePointZero);
      const auto & t = tf.transform.translation;
      const auto & q = tf.transform.rotation;
      // rotation matrix of the quaternion
      const double xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z, xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
      const double wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
      const double R[3][3] = {{1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)},
        {2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)}, {2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)}};
      const float k = scale * texture_.width / static_cast<float>(cam.width);   // camera pixels -> screen
      for (const auto & [idx, c] : tracked) {
        if (now - c.received > 30.0) {
          continue;
        }
        const double p[3] = {c.position[0], c.position[1], c.position[2]};
        const double x = R[0][0] * p[0] + R[0][1] * p[1] + R[0][2] * p[2] + t.x;
        const double y = R[1][0] * p[0] + R[1][1] * p[1] + R[1][2] * p[2] + t.y;
        const double z = R[2][0] * p[0] + R[2][1] * p[1] + R[2][2] * p[2] + t.z;
        double u = 0, v = 0;
        if (project_fisheye(cam, x, y, z, u, v) && u >= 0 && v >= 0 && u < cam.width && v < cam.height) {
          at[idx] = ImVec2(a.x + static_cast<float>(u) * k, a.y + static_cast<float>(v) * k);
        }
      }
    } catch (const tf2::TransformException &) {
    }
    for (const auto & [idx, p] : at) {
      const bool sel = idx == selected;
      const ImU32 col = ImGui::GetColorU32(sel ? theme::CYAN : ImVec4(theme::TEXT.x, theme::TEXT.y, theme::TEXT.z, 0.55f));
      dl->AddCircle(p, sel ? 22.0f : 4.0f, col, 24, sel ? 2.5f : 1.5f);
      char label[16];
      snprintf(label, sizeof(label), "K%d", idx);
      const ImVec2 ts = ImGui::CalcTextSize(label), lp(p.x + 7, p.y - 7);
      dl->AddRectFilled(ImVec2(lp.x - 2, lp.y - 1), ImVec2(lp.x + ts.x + 2, lp.y + ts.y + 1),
        ImGui::GetColorU32(ImVec4(theme::BG.x, theme::BG.y, theme::BG.z, 0.7f)), 2.0f);
      dl->AddText(lp, ImGui::GetColorU32(sel ? theme::CYAN : theme::TEXT), label);
    }
    if (clicked) {
      int best = -1;
      float best_d = 40.0f;   // px on screen
      for (const auto & [idx, p] : at) {
        const float d = std::hypot(p.x - mouse.x, p.y - mouse.y);
        if (d < best_d) {
          best_d = d;
          best = idx;
        }
      }
      std::lock_guard<std::mutex> lock(state.mutex);
      if (holding) {
        state.selection.message = "holding a cube: choose its place in the 3D view";
        state.selection.message_at = now;
      } else if (best >= 0) {
        if (best != state.selection.cube) {
          state.selection.has_goal = false;
        }
        state.selection.cube = best;
      }
    }
  }
}

void CameraView::top_overlay(State & state, ImVec2 a, ImVec2 b, bool clicked, bool hovered)
{
  CameraModel cam;
  std::map<int, TrackedCube> tracked;
  std::map<int, CubeMarker> markers;
  CubeSelection sel;
  ReachTable reach;
  int held = -1;
  bool holding = false;
  CubeDrag drag;
  std::deque<std::array<float, 3>> test_clicks;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    cam = state.camera_models[FEED_TOP];
    tracked = state.tracked;
    markers = state.cubes;
    sel = state.selection;
    reach = state.reach;
    holding = !state.holding.cube.empty();
    held = cube_index(state.holding.cube);
    drag = state.drag;
    test_clicks.swap(state.test_camera_clicks);
  }
  if (!cam.valid || !cam.pinhole || state.tf == nullptr) {
    return;
  }
  geometry_msgs::msg::TransformStamped tf;
  try {
    tf = state.tf->lookupTransform("base_link", cam.frame, tf2::TimePointZero);
  } catch (const tf2::TransformException &) {
    return;
  }
  const auto & t = tf.transform.translation;
  const auto & q = tf.transform.rotation;
  const Quaternion rot{static_cast<float>(q.x), static_cast<float>(q.y), static_cast<float>(q.z), static_cast<float>(q.w)};
  const Vector3 eye{static_cast<float>(t.x), static_cast<float>(t.y), static_cast<float>(t.z)};
  const float k = (b.x - a.x) / static_cast<float>(cam.width);   // camera pixels -> screen
  const float fx = static_cast<float>(cam.fx) * k, fy = static_cast<float>(cam.fy) * k;
  const float cx = a.x + static_cast<float>(cam.cx) * k, cy = a.y + static_cast<float>(cam.cy) * k;
  const auto project = [&](Vector3 p, ImVec2 & out) {   // base_link -> screen; false behind the camera
      const Vector3 c = Vector3RotateByQuaternion(Vector3Subtract(p, eye), QuaternionInvert(rot));
      if (c.z < 0.02f) {
        return false;
      }
      out = ImVec2(cx + fx * c.x / c.z, cy + fy * c.y / c.z);
      return true;
    };
  const auto ray_at = [&](ImVec2 s) {
      const Vector3 d{(s.x - cx) / fx, (s.y - cy) / fy, 1.0f};
      return Ray{eye, Vector3Normalize(Vector3RotateByQuaternion(d, rot))};
    };
  ImDrawList * dl = ImGui::GetWindowDrawList();
  dl->PushClipRect(a, b, true);
  const auto line = [&](Vector3 p0, Vector3 p1, ImU32 col, float w) {
      ImVec2 s0, s1;
      if (project(p0, s0) && project(p1, s1)) {
        dl->AddLine(s0, s1, col, w);
      }
    };
  // a cube's edges
  const auto box = [&](Vector3 c, float yaw, float edge, ImU32 col, float w) {
      const float h = edge / 2, cs = std::cos(yaw), sn = std::sin(yaw);
      const auto corner = [&](int i, float z) {
          const float x = (i == 0 || i == 3) ? -h : h, y = i < 2 ? -h : h;
          return Vector3{c.x + cs * x - sn * y, c.y + sn * x + cs * y, c.z + z};
        };
      for (int i = 0; i < 4; ++i) {
        line(corner(i, h), corner((i + 1) % 4, h), col, w);
        line(corner(i, -h), corner((i + 1) % 4, -h), col, w * 0.6f);
        line(corner(i, -h), corner(i, h), col, w * 0.6f);
      }
    };
  const auto with_alpha = [](const ImVec4 & c, float alpha) {return ImGui::GetColorU32(ImVec4(c.x, c.y, c.z, alpha));};
  const auto label = [&](ImVec2 p, const char * text, ImU32 col) {
      const ImVec2 ts = ImGui::CalcTextSize(text), lp(p.x - ts.x / 2, p.y - ts.y - 6);
      dl->AddRectFilled(ImVec2(lp.x - 3, lp.y - 1), ImVec2(lp.x + ts.x + 3, lp.y + ts.y + 1), with_alpha(theme::BG, 0.75f), 2.0f);
      dl->AddText(lp, col, text);
    };
  const double now = now_s();
  const float top = state.table_top;

  // where a cube can be put down, while a table click means that
  if (holding || sel.cube >= 0 || drag.cube >= 0) {
    for (const bool outer : {false, true}) {
      bool have = false;
      Vector3 prev{};
      for (float pan = -90.0f; pan <= 90.0f; pan += 3.0f) {
        float near = 0.0f, far = 0.0f;
        const bool ok = reach_band(reach, pan, Reach::Place, near, far);
        const float r = outer ? far : near;
        const Vector3 p{r * std::cos(pan * DEG2RAD), r * std::sin(pan * DEG2RAD), top};
        if (ok && have) {
          line(prev, p, with_alpha(theme::OK, 0.7f), 2.0f);
        }
        have = ok;
        prev = p;
      }
    }
  }
  // the cubes, as the detector reads them: an outline beside its cube means a wrong calibration
  std::vector<PickBox> boxes;
  for (const auto & [idx, c] : tracked) {
    if (idx == held || now - c.received > 2.0) {
      continue;
    }
    boxes.push_back(PickBox{idx, c.position, c.yaw, c.edge});
    const bool live = now - c.seen < CUBE_LIVE_S;
    const bool selected = holding ? idx == sel.stack_on : idx == sel.cube;
    const auto m = markers.find(idx);
    const ImVec4 own = m != markers.end() ? ImVec4(m->second.rgba[0], m->second.rgba[1], m->second.rgba[2], 1.0f) : theme::TEXT;
    const Vector3 centre{c.position[0], c.position[1], c.position[2]};
    box(centre, c.yaw, c.edge, with_alpha(selected ? (holding ? theme::AMBER : theme::CYAN) : own, live ? 1.0f : 0.4f),
      selected ? 3.0f : 1.8f);
    ImVec2 at;
    if (project(Vector3{centre.x, centre.y, centre.z + c.edge / 2 + 0.012f}, at)) {
      char text[48];
      snprintf(text, sizeof(text), selected ? "K%d  %.1f, %.1f cm" : "K%d", idx, centre.x * 100.0f, centre.y * 100.0f);
      label(at, text, ImGui::GetColorU32(selected ? theme::CYAN : live ? theme::TEXT : theme::DIM));
    }
  }
  // the chosen target
  const float edge = 0.03f;
  if (holding && sel.has_target) {
    box(Vector3{sel.x, sel.y, top + edge / 2}, sel.any_yaw ? std::atan2(sel.y, sel.x) : sel.yaw_deg * DEG2RAD, edge,
      with_alpha(theme::AMBER, 0.9f), 2.0f);
  } else if (!holding && sel.has_goal) {
    box(Vector3{sel.goal_x, sel.goal_y, top + edge / 2}, std::atan2(sel.goal_y, sel.goal_x), edge, with_alpha(theme::ROSE, 0.9f), 2.0f);
  }

  // dropped cubes still to be moved (faint), and the one being dragged
  const auto ghost = [&](int cube, float x, float y, float z, const ImVec4 & c, float alpha) {
      const Vector3 centre{x, y, z + edge / 2};
      box(centre, std::atan2(y, x), edge, with_alpha(c, alpha), 2.5f);
      ImVec2 at;
      if (project(Vector3{x, y, z + edge + 0.012f}, at)) {
        label(at, ("K" + std::to_string(cube)).c_str(), with_alpha(c, alpha));
      }
      const auto from = tracked.find(cube);
      if (from != tracked.end() && cube != held) {
        line(Vector3{from->second.position[0], from->second.position[1], from->second.position[2]}, centre,
          with_alpha(c, alpha * 0.7f), 2.0f);
      }
    };
  for (const PendingMove & m : pending_moves(tracked, top)) {
    ghost(m.cube, m.x, m.y, m.z, m.push ? theme::AMBER : theme::ROSE, 0.55f);
  }
  if (drag.cube >= 0 && drag.has_target) {
    ghost(drag.cube, drag.x, drag.y, drag.z, !drag.problem.empty() ? theme::ALERT : drag.push ? theme::AMBER : theme::ROSE, 1.0f);
  }

  // the table point under the mouse, and the clicks: the same as in the 3D view
  const ImVec2 mouse = ImGui::GetIO().MousePos;
  dragger_.update(state, [&](int skip) {
      std::vector<PickBox> others;
      std::copy_if(boxes.begin(), boxes.end(), std::back_inserter(others), [skip](const PickBox & p) {return p.index != skip;});
      return pick_scene(ray_at(mouse), others, top);
    });
  const SceneHit under = pick_scene(ray_at(mouse), boxes, top);
  std::string info;
  if (!sel.message.empty() && now - sel.message_at < 4.0) {
    info = sel.message;
  } else if (hovered && drag.cube < 0 && under.cube < 0 && under.table) {
    char text[64];
    snprintf(text, sizeof(text), "x %.1f  y %.1f cm", under.x * 100.0f, under.y * 100.0f);
    info = text;
  }
  if (!info.empty()) {
    const ImVec2 ts = ImGui::CalcTextSize(info.c_str());
    label(ImVec2((a.x + b.x) / 2, a.y + ts.y + 14), info.c_str(),
      ImGui::GetColorU32(info == sel.message ? theme::AMBER : theme::TEXT));
  }
  dl->PopClipRect();
  if (clicked) {
    TraceLog(LOG_INFO, "top camera click: %s", select_at(state, under).c_str());
  }
  for (const auto & p : test_clicks) {
    ImVec2 s;
    const bool ok = project(Vector3{p[0], p[1], p[2]}, s) && s.x >= a.x && s.y >= a.y && s.x < b.x && s.y < b.y;
    TraceLog(LOG_INFO, "test hook: top camera click: %s",
      ok ? select_at(state, pick_scene(ray_at(s), boxes, top)).c_str() : "outside the image");
  }
}

void CameraView::draw(State & state, bool * open)
{
  if (!ImGui::Begin(window_, open)) {
    ImGui::End();
    return;
  }
  const double now = now_s();
  std::vector<std::string> topics;
  std::string topic;
  double fps, last;
  {
    std::lock_guard<std::mutex> lock(state.mutex);
    topics = state.image_topics;
    const auto & f = state.feeds[feed_];
    topic = f.topic;
    fps = f.rate.hz(now);
    last = f.rate.last();
    if (f.frame.version != version_ && f.frame.width > 0) {
      upload(f.frame);
    }
  }

  // toolbar: topic, crosshair, rate
  ImGui::SetNextItemWidth(std::min(360.0f, ImGui::GetContentRegionAvail().x * 0.6f));
  if (ImGui::BeginCombo("##topic", topic.empty() ? "(no image topic)" : topic.c_str())) {
    for (const auto & t : topics) {
      if (ImGui::Selectable(t.c_str(), t == topic)) {
        std::lock_guard<std::mutex> lock(state.mutex);
        state.feeds[feed_].topic = t;
        state.feeds[feed_].stand_in = false;   // the user's choice stays
        state.feeds[feed_].frame = CameraFrame{};
      }
    }
    ImGui::EndCombo();
  }
  ImGui::SameLine();
  ImGui::Checkbox("crosshair", &crosshair_);
  char info[64];
  snprintf(info, sizeof(info), "%dx%d  %4.1f fps", texture_.width, texture_.height, fps);
  // right-aligned on the toolbar line when it fits, else on a line of its own
  const float info_x = ImGui::GetWindowWidth() - ImGui::CalcTextSize(info).x - 12;
  ImGui::SameLine();
  if (ImGui::GetCursorPosX() + 8 < info_x) {
    ImGui::SetCursorPosX(info_x);
  } else {
    ImGui::NewLine();
  }
  ImGui::TextColored(fps > 10 ? theme::OK : fps > 0 ? theme::AMBER : theme::DIM, "%s", info);

  const ImVec2 pos = ImGui::GetCursorScreenPos();
  const ImVec2 avail = ImGui::GetContentRegionAvail();
  ImDrawList * dl = ImGui::GetWindowDrawList();
  const bool live = last >= 0 && now - last < STALE_S && texture_.id != 0;
  if (texture_.id != 0 && avail.x > 1 && avail.y > 1) {
    const float scale = std::min(avail.x / texture_.width, avail.y / texture_.height);
    const ImVec2 size(texture_.width * scale, texture_.height * scale);
    const ImVec2 a(pos.x + (avail.x - size.x) / 2, pos.y + (avail.y - size.y) / 2);
    const ImVec2 b(a.x + size.x, a.y + size.y);
    ImGui::SetCursorScreenPos(a);
    rlImGuiImageSize(&texture_, static_cast<int>(size.x), static_cast<int>(size.y));
    ImGui::SetCursorScreenPos(a);
    ImGui::InvisibleButton("##image", size);   // takes the mouse: a drag moves a cube, not the window
    // a click travels less than 4 px, as in the 3D view; more is a drag
    const bool clicked = ImGui::IsItemDeactivated() && ImGui::IsMouseReleased(ImGuiMouseButton_Left) &&
      ImGui::GetIO().MouseDragMaxDistanceSqr[ImGuiMouseButton_Left] < 16.0f;
    if (!live) {
      dl->AddRectFilled(a, b, ImGui::GetColorU32(ImVec4(0, 0, 0, 0.6f)));
    }
    if (topic.rfind("/wrist_camera/", 0) == 0) {
      wrist_overlay(state, a, scale, clicked);
    } else if (topic.rfind("/top_camera/", 0) == 0) {
      top_overlay(state, a, b, clicked, ImGui::IsItemHovered());
    }
    brackets(dl, ImVec2(a.x + 6, a.y + 6), ImVec2(b.x - 6, b.y - 6), ImGui::GetColorU32(live ? theme::CYAN : theme::DIM));
    if (crosshair_) {
      const ImVec2 c((a.x + b.x) / 2, (a.y + b.y) / 2);
      const ImU32 col = ImGui::GetColorU32(ImVec4(theme::CYAN.x, theme::CYAN.y, theme::CYAN.z, 0.7f));
      dl->AddLine(ImVec2(c.x - 18, c.y), ImVec2(c.x - 5, c.y), col, 1.5f);
      dl->AddLine(ImVec2(c.x + 5, c.y), ImVec2(c.x + 18, c.y), col, 1.5f);
      dl->AddLine(ImVec2(c.x, c.y - 18), ImVec2(c.x, c.y - 5), col, 1.5f);
      dl->AddLine(ImVec2(c.x, c.y + 5), ImVec2(c.x, c.y + 18), col, 1.5f);
    }
    dl->AddRectFilled(ImVec2(a.x + 12, a.y + 12), ImVec2(a.x + 40 + ImGui::CalcTextSize("NO SIGNAL").x, a.y + 33),
      ImGui::GetColorU32(ImVec4(theme::BG.x, theme::BG.y, theme::BG.z, 0.75f)), 2.0f);
    if (live && static_cast<int>(now * 1.5) % 2 == 0) {
      dl->AddCircleFilled(ImVec2(a.x + 22, a.y + 22), 5.0f, ImGui::GetColorU32(theme::ALERT));
    }
    dl->AddText(ImVec2(a.x + 32, a.y + 13), ImGui::GetColorU32(live ? theme::TEXT : theme::AMBER),
      live ? "LIVE" : "NO SIGNAL");
  } else {
    const char * text = topic.empty() ? "no image topic" : "waiting for frames ...";
    const ImVec2 size = ImGui::CalcTextSize(text);
    dl->AddText(ImVec2(pos.x + (avail.x - size.x) / 2, pos.y + (avail.y - size.y) / 2),
      ImGui::GetColorU32(theme::DIM), text);
  }
  ImGui::End();
}

}  // namespace so101_dashboard
