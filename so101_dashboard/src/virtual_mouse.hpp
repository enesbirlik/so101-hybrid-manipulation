// The test hook's mouse and keys: a script of steps fed to Dear ImGui as real input events, one frame at a time.
// For a dashboard without a window (SO101_DASHBOARD_HEADLESS) and for repeatable takes. GUI thread only.
#pragma once

#include <deque>
#include <string>

#include <imgui.h>

namespace so101_dashboard
{

class VirtualMouse
{
public:
  // mouse X Y [SECONDS] | mouse_down | mouse_up | mouse_wait SECONDS | key esc|f1..f12 | shift 0|1
  // False: not one of these.
  bool add(const std::string & line);
  void update(double now);   // before the ImGui frame starts
  bool used() const {return used_;}

private:
  struct Step {std::string cmd, arg; float x = 0, y = 0, seconds = 0;};
  std::deque<Step> steps_;
  ImVec2 pos_{0, 0}, from_{0, 0};
  double started_ = -1.0;
  bool used_ = false;
  ImGuiKey release_ = ImGuiKey_None;
};

}  // namespace so101_dashboard
