#include "virtual_mouse.hpp"

#include <algorithm>
#include <cstdlib>
#include <sstream>

#include <raylib.h>

namespace so101_dashboard
{

bool VirtualMouse::add(const std::string & line)
{
  std::istringstream in(line);
  Step s;
  in >> s.cmd;
  if (s.cmd == "mouse") {
    in >> s.x >> s.y >> s.seconds;
  } else if (s.cmd == "mouse_wait") {
    in >> s.seconds;
  } else if (s.cmd == "key" || s.cmd == "shift") {
    in >> s.arg;
  } else if (s.cmd != "mouse_down" && s.cmd != "mouse_up") {
    return false;
  }
  steps_.push_back(s);
  used_ = true;
  return true;
}

void VirtualMouse::update(double now)
{
  ImGuiIO & io = ImGui::GetIO();
  if (used_ && IsWindowFocused()) {   // raylib's own mouse position would win over the event (a hidden window counts as focused)
    SetMousePosition(static_cast<int>(pos_.x), static_cast<int>(pos_.y));
  }
  if (release_ != ImGuiKey_None) {
    io.AddKeyEvent(release_, false);
    release_ = ImGuiKey_None;
    return;
  }
  if (steps_.empty()) {
    return;
  }
  const Step s = steps_.front();
  if (started_ < 0) {
    started_ = now;
    from_ = pos_;
  }
  const float t = s.seconds > 0 ? std::min(1.0f, static_cast<float>(now - started_) / s.seconds) : 1.0f;
  if (s.cmd == "mouse") {
    const float e = t * t * (3 - 2 * t);   // starts and stops softly, like a hand
    pos_ = ImVec2(from_.x + (s.x - from_.x) * e, from_.y + (s.y - from_.y) * e);
    io.AddMousePosEvent(pos_.x, pos_.y);
  } else if (s.cmd == "mouse_down" || s.cmd == "mouse_up") {
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, s.cmd == "mouse_down");
  } else if (s.cmd == "shift") {
    io.AddKeyEvent(ImGuiMod_Shift, s.arg == "1");
  } else if (s.cmd == "key") {
    release_ = s.arg == "esc" ? ImGuiKey_Escape : s.arg.size() > 1 && s.arg[0] == 'f' ?
      static_cast<ImGuiKey>(ImGuiKey_F1 + std::clamp(std::atoi(s.arg.c_str() + 1), 1, 12) - 1) : ImGuiKey_None;
    if (release_ != ImGuiKey_None) {
      io.AddKeyEvent(release_, true);
    }
  }
  if (t >= 1.0f) {
    steps_.pop_front();
    started_ = -1.0;
  }
}

}  // namespace so101_dashboard
