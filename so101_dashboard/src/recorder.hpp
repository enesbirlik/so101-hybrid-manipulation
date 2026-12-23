// Records the dashboard's own picture to an MP4 (30 fps, through ffmpeg), at the window's size. The frames come
// from the GPU, not from the screen: other windows, notifications or a hidden window do not matter.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <raylib.h>

namespace so101_dashboard
{

class Recorder
{
public:
  ~Recorder();   // before CloseWindow
  // `path` empty: ~/Videos/so101_dashboard_<time>.mp4. False (and message()) when ffmpeg does not start.
  bool start(const std::string & path = "");
  void stop();   // waits for the file to be complete
  bool active() const {return pipe_ != nullptr;}
  double seconds() const;
  const std::string & message() const {return message_;}

  // Around the drawing of a frame while active(): begin() sends it into a texture, end() shows and saves it.
  void begin();
  void end();

private:
  void write_frames();

  static constexpr double FPS = 30.0;
  FILE * pipe_ = nullptr;
  RenderTexture2D target_{};
  double started_ = 0.0;
  uint64_t frames_ = 0;          // handed to the writer
  std::string path_, message_;
  // writer thread: ffmpeg may take longer than a frame now and then
  using Frame = std::shared_ptr<std::vector<uint8_t>>;
  std::thread writer_;
  std::mutex mutex_;
  std::condition_variable wake_;
  std::deque<Frame> queue_;
  bool closing_ = false;
};

}  // namespace so101_dashboard
