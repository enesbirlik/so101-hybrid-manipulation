#include "recorder.hpp"

#include <csignal>
#include <cstdlib>
#include <ctime>
#include <filesystem>

#include <rlgl.h>

namespace so101_dashboard
{

Recorder::~Recorder()
{
  stop();
  if (target_.id != 0) {
    UnloadRenderTexture(target_);
  }
}

double Recorder::seconds() const
{
  return active() ? GetTime() - started_ : 0.0;
}

bool Recorder::start(const std::string & path)
{
  if (active()) {
    return false;
  }
  path_ = path;
  if (path_.empty()) {
    const char * home = std::getenv("HOME");
    char name[64];
    const std::time_t t = std::time(nullptr);
    std::strftime(name, sizeof(name), "so101_dashboard_%Y%m%d_%H%M%S.mp4", std::localtime(&t));
    path_ = std::string(home ? home : ".") + "/Videos/" + name;
  }
  if (path_.find('\'') != std::string::npos) {
    message_ = "a file name without ' please";
    return false;
  }
  std::error_code ec;
  const auto dir = std::filesystem::path(path_).parent_path();
  if (!dir.empty()) {
    std::filesystem::create_directories(dir, ec);
  }
  // H.264 needs even sizes
  const int w = GetScreenWidth() / 2 * 2, h = GetScreenHeight() / 2 * 2;
  if (target_.id != 0) {
    UnloadRenderTexture(target_);
  }
  target_ = LoadRenderTexture(w, h);
  std::signal(SIGPIPE, SIG_IGN);   // an ffmpeg that quits must not take the dashboard down
  // OpenGL's rows go bottom to top: vflip. Its own process group: Ctrl-C on the launch must not cut the file off
  const std::string cmd = "exec setsid ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgba -s " + std::to_string(w) + "x" +
    std::to_string(h) + " -r 30 -i - -vf vflip -c:v libx264 -preset veryfast -crf 16 -pix_fmt yuv420p "
    "-movflags +faststart '" + path_ + "'";
  pipe_ = popen(cmd.c_str(), "w");
  if (pipe_ == nullptr) {
    message_ = "could not start ffmpeg";
    return false;
  }
  frames_ = 0;
  started_ = GetTime();
  closing_ = false;
  writer_ = std::thread([this] {write_frames();});
  message_ = "recording to " + path_;
  TraceLog(LOG_INFO, "recorder: %s", message_.c_str());
  return true;
}

void Recorder::stop()
{
  if (!active()) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    closing_ = true;
  }
  wake_.notify_one();
  writer_.join();
  const bool ok = pclose(pipe_) == 0;
  pipe_ = nullptr;
  message_ = (ok ? "saved " : "ffmpeg failed: ") + path_;
  TraceLog(LOG_INFO, "recorder: %s (%.1f s)", message_.c_str(), static_cast<double>(frames_) / FPS);
}

void Recorder::begin()
{
  BeginTextureMode(target_);
}

void Recorder::end()
{
  EndTextureMode();
  const Rectangle all{0, 0, static_cast<float>(target_.texture.width), -static_cast<float>(target_.texture.height)};
  DrawTextureRec(target_.texture, all, Vector2{0, 0}, WHITE);
  // as many frames as the clock asks for: a slow frame is repeated, so the video keeps real time
  const uint64_t due = static_cast<uint64_t>(seconds() * FPS) + 1;
  if (due <= frames_) {
    return;
  }
  rlDrawRenderBatchActive();
  const size_t size = static_cast<size_t>(target_.texture.width) * target_.texture.height * 4;
  auto * px = static_cast<uint8_t *>(rlReadTexturePixels(target_.texture.id, target_.texture.width,
    target_.texture.height, target_.texture.format));
  if (px == nullptr) {
    return;
  }
  auto frame = std::make_shared<std::vector<uint8_t>>(px, px + size);
  MemFree(px);
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (queue_.size() > 60) {
      return;   // ffmpeg does not keep up: the next frame makes up for this one by repeating
    }
    for (; frames_ < due; ++frames_) {
      queue_.push_back(frame);
    }
  }
  wake_.notify_one();
}

void Recorder::write_frames()
{
  while (true) {
    Frame frame;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      wake_.wait(lock, [this] {return closing_ || !queue_.empty();});
      if (queue_.empty()) {
        return;
      }
      frame = queue_.front();
      queue_.pop_front();
    }
    fwrite(frame->data(), 1, frame->size(), pipe_);
  }
}

}  // namespace so101_dashboard
