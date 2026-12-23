// ROS side of the dashboard: subscriptions run on a background executor and write into State,
// which the render loop reads under the mutex.
#pragma once

#include <array>
#include <atomic>
#include <cmath>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <control_msgs/msg/dynamic_joint_state.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <vision_msgs/msg/detection3_d_array.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>
#include <std_msgs/msg/string.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

namespace so101_dashboard
{

double now_s();  // steady clock, seconds since start

// "cube_3", "3", "K3" -> 3; -1 for anything else.
int cube_index(const std::string & id);

// Fixed-size ring of (t, value), for the rolling plots.
class History
{
public:
  History() : History(6000) {}   // 60 s at 100 Hz
  explicit History(size_t capacity) : t_(capacity), v_(capacity) {}
  void push(double t, double v);
  // Copies the samples in time order.
  void ordered(std::vector<double> & t, std::vector<double> & v) const;
  size_t size() const { return full_ ? t_.size() : head_; }

private:
  std::vector<double> t_, v_;
  size_t head_ = 0;
  bool full_ = false;
};

// Messages per second over the last second.
class RateMeter
{
public:
  void tick(double t);
  double hz(double t) const;
  double last() const { return stamps_.empty() ? -1.0 : stamps_.back(); }

private:
  mutable std::deque<double> stamps_;
};

struct Joint
{
  double position = NAN;  // rad
  double velocity = NAN;  // rad/s
  // servo telemetry from /dynamic_joint_states (NAN without it, e.g. on mock hardware)
  double load = NAN;         // % of the torque limit
  double current = NAN;      // A
  double temperature = NAN;  // deg C
  double voltage = NAN;      // V
  History position_hist;     // deg
  History load_hist;         // %
  History current_hist;      // mA
  History temperature_hist;  // deg C
};

// Latest decoded camera frame, RGB8.
struct CameraFrame
{
  std::vector<uint8_t> rgb;
  int width = 0, height = 0;
  uint64_t version = 0;
};

// One camera panel's image stream: the topic it shows, its newest frame and rate.
struct ImageFeed
{
  std::string topic;           // chosen in the panel; empty = the preferred one once it appears
  bool stand_in = false;       // CAMERA shows the top camera because there is no wrist camera
  bool shown = true;           // panel closed: no subscription, no decoding
  CameraFrame frame;
  RateMeter rate;
};

// The camera panels: CAMERA (wrist camera by default) and TOP CAMERA (the fixed scene camera).
constexpr int FEED_WRIST = 0, FEED_TOP = 1, N_FEEDS = 2;
constexpr const char * FEED_PREFERRED[N_FEEDS] = {"/wrist_camera/image_raw/compressed",
  "/top_camera/image_raw/compressed"};

// A LINE_LIST marker (the camera field of view): point pairs in `frame`.
struct LineMarker
{
  std::string frame;
  std::vector<std::array<float, 3>> points;
  double received = -1.0;
};

// A detected cube (so101_perception's cube detector, /cubes/markers): a box in `frame`.
struct CubeMarker
{
  std::string frame;
  std::array<float, 3> position{};
  float yaw = 0.0f;                 // rad about z; the detector only reports yaw
  float edge = 0.03f;               // m
  std::array<float, 4> rgba{};      // alpha < 0.5: remembered, out of view
  std::string label;
};

// The plan move_group published last (/display_planned_path), for the ghost robot.
struct Ghost
{
  std::vector<std::string> joints;
  std::vector<double> times;                   // s from the start
  std::vector<std::vector<double>> positions;  // per point, in `joints` order
  double received = -1.0;
};

// A camera's intrinsics (/wrist_camera/camera_info: equidistant fisheye; /top_camera/camera_info:
// pinhole), to put the cubes into its image and turn a click into a cube or a table point.
struct CameraModel
{
  bool valid = false;
  bool pinhole = false;
  std::string frame;
  int width = 0, height = 0;
  double fx = 0, fy = 0, cx = 0, cy = 0;
  double d[4] = {0, 0, 0, 0};
};

// How far the top camera reads a just-placed cube from where the arm put it (its own check: a large
// offset over several places means the camera was moved since its calibration).
struct CameraCheck
{
  static constexpr float WARN_M = 0.015f;
  uint64_t placed_seq = 0;                   // the place already compared
  std::deque<std::array<float, 2>> offsets;  // camera - arm [m], newest last, at most 3
  // the mean offset; false when nothing was compared yet
  bool mean(float & dx, float & dy) const
  {
    dx = dy = 0.0f;
    for (const auto & o : offsets) {
      dx += o[0] / static_cast<float>(offsets.size());
      dy += o[1] / static_cast<float>(offsets.size());
    }
    return !offsets.empty();
  }
  bool moved() const
  {
    float dx, dy;
    return offsets.size() >= 2 && mean(dx, dy) && std::hypot(dx, dy) > WARN_M;
  }
};

// A cube from /cubes/tracked (the detector's filter, or the FAKE cube on mock), in base_link; from
// /top_camera/cubes/tracked while nothing publishes /cubes/tracked (no wrist camera).
struct TrackedCube
{
  std::array<float, 3> position{};
  float yaw = 0.0f;       // rad, folded into [-45, 45) deg
  float edge = 0.03f;     // m
  float score = 0.0f;     // >= 0.5: stable
  double received = -1.0;
  double seen = 0.0;      // now_s() time of the last image the cube was seen in (header.stamp; < 0 early on)
};

// The pick node's reach table (/cube_pick_place/reach, latched): per pan (base_link, deg), the
// radii [m] at which some cube yaw / every cube yaw can be grasped, and the place band (vertical
// jaws: where a held cube can be put down); NaN = nothing at that pan (place: not in the table).
struct ReachRow
{
  float pan_deg = 0.0f, near = NAN, far = NAN, near_all = NAN, far_all = NAN, place_near = NAN, place_far = NAN;
};
struct ReachTable
{
  std::vector<ReachRow> rows;   // sorted by pan; empty: no table (older pick node), the fixed ring applies
  double received = -1.0;
};

// The last successful PlaceCube result: where the held cube was put down (base_link).
struct PlacedResult
{
  int cube = -1;            // -1: not known (e.g. "cube (held at start)")
  std::array<float, 3> position{};
  float yaw_deg = NAN;      // the goal's yaw, NaN: any
  double at = -1.0;
  uint64_t seq = 0;         // bumped on every new result
};

// The pick node's own state topic (/cube_pick_place/state, transient-local JSON), when it has one.
struct PickNodeState
{
  double received = -1.0;   // -1: never heard (older pick node): the dashboard keeps its own record
  bool busy = false;
  std::string held;         // "cube_<k>", empty when nothing is held
  std::string action;       // the running goal: "pick", "place", "overview", ... or empty
  std::string last_action;  // the last finished pick/place ("last" object), its cube and outcome
  std::string last_cube;
  bool last_success = false;
  std::string dropped_cube;    // "dropped" object: the cube the jaws lost, cleared by the next pick
  std::string dropped_phase;
};

// What the dashboard believes is between the jaws: from the PickCube / PlaceCube results, or from
// the pick node's state topic when there is one.
struct Holding
{
  std::string cube;         // "cube_<k>", empty: nothing held
  bool uncertain = false;   // e.g. a pick stopped during the lift
  std::string source;       // "pick result", "pick node", ...
};

// Cube selection and place target of the 3D view. GUI thread only.
struct CubeSelection
{
  int cube = -1;            // selected cube index, -1: none
  int stack_on = -1;        // while holding: the cube clicked as the place target, -1: none
  bool has_target = false;  // while holding: a table point was clicked
  float x = 0.0f, y = 0.0f; // that point, base_link [m]
  float yaw_deg = 0.0f;     // yaw of the placed cube
  bool any_yaw = false;     // NaN to the action: the smallest wrist roll change
  // PUSH / FAST: with a cube selected and nothing held, a table click sets where it goes
  bool has_goal = false;
  float goal_x = 0.0f, goal_y = 0.0f;
  // knock over (so101_topple)
  int topple_dir = 0;       // index into TOPPLE_DIRS
  bool topple_top_only = false;
  bool has_click = false;   // the last table click (nothing held), for typing a queue step
  float cx = 0.0f, cy = 0.0f;
  double knock_hover_at = -1.0;   // now_s() while the KNOCK OVER controls are hovered: the 3D view previews the sweep
  std::string message;      // why the last click was refused
  double message_at = -1.0;
};

// Drag and drop: a cube dragged with the mouse, in the 3D view or on the top camera image.
struct CubeDrag
{
  int cube = -1;            // the dragged cube, -1: none
  bool push = false;        // Shift: slide it there over the table, not gripped (so101_push)
  bool has_target = false;  // over a cube or a table point where it could go
  int on = -1;              // over this cube: stack on it, -1: the table point x, y
  float x = 0.0f, y = 0.0f; // the target, base_link [m]
  float z = 0.0f;           // what it would stand on
  std::string problem;      // why it cannot go there, empty: it can
};

struct TaskStatus
{
  bool running = false;
  std::string label;
  std::string phase;     // move_group feedback ("PLANNING", "MONITOR", ...), pick/place phase or "running"
  std::string detail;    // pick/place feedback detail
  double started = 0.0;
  std::vector<std::pair<std::string, double>> phases;   // pick/place: each phase and when it began
};

struct TaskLogEntry
{
  std::string clock;     // wall time it started, HH:MM:SS
  std::string label;
  std::string result;
  double duration = 0.0;
  bool ok = false;
  std::string details;   // tooltip: the phases a pick/place went through
  // The timeline: each phase and when it began, s from the task start (pick/place feedback, or the
  // "| step 1.23s" marks a helper script prints, e.g. so101_fast_pick)
  std::vector<std::pair<std::string, double>> phases;
};

// Frame timing for the test hook's `perf` command: means over the last PerfStats::N frames. GUI thread only.
struct PerfStats
{
  static constexpr int N = 240;
  double frame_ms[N] = {}, view_ms[N] = {};
  int frames = 0, views = 0;
  void add_frame(double ms) {frame_ms[frames++ % N] = ms;}
  void add_view(double ms) {view_ms[views++ % N] = ms;}
  static double mean(const double * v, int count)
  {
    const int n = count < N ? count : N;
    double s = 0;
    for (int i = 0; i < n; ++i) {
      s += v[i];
    }
    return n > 0 ? s / n : 0.0;
  }
};

struct State
{
  std::mutex mutex;
  std::vector<std::string> joint_order;  // base to gripper
  std::map<std::string, Joint> joints;
  RateMeter joint_states_rate;
  std::string robot_description;
  uint64_t description_version = 0;   // bumped on every new description
  tf2_ros::Buffer * tf = nullptr;      // thread-safe on its own, no mutex needed

  std::vector<std::string> image_topics;   // every sensor_msgs/CompressedImage topic
  std::array<ImageFeed, N_FEEDS> feeds;   // FEED_WRIST, FEED_TOP
  LineMarker fov;
  std::map<int, CubeMarker> cubes;     // by cube index
  std::map<int, TrackedCube> tracked;  // by cube index, the last /cubes/tracked
  std::array<CameraModel, N_FEEDS> camera_models;   // FEED_WRIST, FEED_TOP
  double wrist_cubes_at = -1.0;        // now_s() of the last /cubes/tracked or /cubes/markers message
  bool cubes_from_top = false;         // the cubes come from the top camera's detector
  CameraCheck camera_check;
  float table_top = 0.0f;              // z of the drawn table (GUI thread only)
  std::deque<std::array<float, 3>> test_camera_clicks;   // test hook: click the top camera image here (base_link)
  PickNodeState pick_node;
  Holding holding;
  PlacedResult placed;
  ReachTable reach;
  CubeSelection selection;
  CubeDrag drag;
  std::atomic<uint64_t> stops{0};      // +1 per STOP: the queue starts nothing after it
  std::deque<std::string> test_commands;   // SO101_DASHBOARD_TEST=1: from /so101_dashboard/test
  std::deque<std::string> view_commands;   // ... those the main loop leaves to the 3D view
  std::string focus_window;                // test hook: bring this panel to the front next frame
  std::string screenshot;                  // file name of a requested screenshot (test hook)
  PerfStats perf;                          // GUI thread only

  TaskStatus task;
  std::deque<TaskLogEntry> task_log;   // newest first
  uint64_t tasks_finished = 0;         // +1 per finished task (the queue waits on it)
  double torque = NAN;                 // torque/enable state: 1 on, 0 off, NAN unknown
  Ghost ghost;
};

class RosLink : public rclcpp::Node
{
public:
  explicit RosLink(State & state);

private:
  void on_joint_states(const sensor_msgs::msg::JointState & msg);
  void on_dynamic_joint_states(const control_msgs::msg::DynamicJointState & msg);
  void on_image(const sensor_msgs::msg::CompressedImage & msg, int feed);
  void on_tracked(const vision_msgs::msg::Detection3DArray & msg, bool top);
  void on_markers(const visualization_msgs::msg::MarkerArray & msg, bool top);
  // Which detector the cubes come from: the wrist's, or the top camera's while the wrist's is silent.
  // False: ignore this message. state_.mutex held.
  bool use_cubes(bool top);
  void on_pick_state(const std_msgs::msg::String & msg);
  // Lists image topics and follows the camera panel's choice.
  void refresh_image_topics();

  State & state_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_states_sub_;
  rclcpp::Subscription<control_msgs::msg::DynamicJointState>::SharedPtr dynamic_joint_states_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr description_sub_;
  std::array<rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr, N_FEEDS> image_sub_;
  std::array<std::string, N_FEEDS> subscribed_image_topic_;
  rclcpp::Subscription<visualization_msgs::msg::Marker>::SharedPtr fov_sub_;
  rclcpp::Subscription<visualization_msgs::msg::MarkerArray>::SharedPtr cubes_sub_, top_cubes_sub_;
  rclcpp::Subscription<vision_msgs::msg::Detection3DArray>::SharedPtr tracked_sub_, top_tracked_sub_;
  std::array<rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr, N_FEEDS> camera_info_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr pick_state_sub_;
  rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr reach_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr test_sub_;
  rclcpp::TimerBase::SharedPtr topics_timer_;
  rclcpp::CallbackGroup::SharedPtr image_group_;   // decoding must not hold up the joint states
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
};

}  // namespace so101_dashboard
