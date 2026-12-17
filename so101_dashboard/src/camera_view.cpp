#include "camera_view.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <mutex>

#include <tf2/exceptions.h>

#include <imgui.h>
#include <rlImGui.h>

#include "panels.hpp"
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
    const bool clicked = ImGui::IsItemClicked(ImGuiMouseButton_Left);
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    if (!live) {
      dl->AddRectFilled(a, b, ImGui::GetColorU32(ImVec4(0, 0, 0, 0.6f)));
    }
    // the cubes, put into the image (wrist camera only): click one to select it, the selected one ringed
    CameraModel cam;
    std::map<int, TrackedCube> tracked;
    int selected = -1;
    bool holding = false;
    {
      std::lock_guard<std::mutex> lock(state.mutex);
      cam = state.camera_model;
      tracked = state.tracked;
      selected = state.selection.cube;
      holding = !state.holding.cube.empty();
    }
    if (cam.valid && state.tf != nullptr && topic.rfind("/wrist_camera/", 0) == 0 && texture_.width > 0) {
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
            state.selection.fast_target = false;
          }
          state.selection.cube = best;
        }
      }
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
