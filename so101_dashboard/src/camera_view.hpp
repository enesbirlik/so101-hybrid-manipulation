// Camera panel: any sensor_msgs/CompressedImage topic. Two of them: CAMERA (the wrist camera by default)
// and TOP CAMERA (the fixed scene camera, top_camera.launch.py).
#pragma once

#include <imgui.h>
#include <raylib.h>

#include "pick_place_ui.hpp"
#include "ros_link.hpp"

namespace so101_dashboard
{

class CameraView
{
public:
  // feed: FEED_WRIST or FEED_TOP (State::feeds); window: the panel's name (WIN_CAMERA, WIN_TOP_CAMERA)
  CameraView(int feed, const char * window)
  : feed_(feed), window_(window) {}
  ~CameraView();   // before CloseWindow
  void draw(State & state, bool * open);

private:
  void upload(const CameraFrame & frame);
  // The cubes put into the image (a..b on screen, or from a at `scale`); a click selects.
  void wrist_overlay(State & state, ImVec2 a, float scale, bool clicked);
  // Top camera: also the place target and the table; clicks and drags work as in the 3D view.
  void top_overlay(State & state, ImVec2 a, ImVec2 b, bool clicked, bool hovered);

  int feed_;
  const char * window_;
  Texture2D texture_{};
  uint64_t version_ = 0;
  bool crosshair_ = false;
  CubeDragger dragger_;
};

}  // namespace so101_dashboard
