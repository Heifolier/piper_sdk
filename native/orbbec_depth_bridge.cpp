// Orbbec 深度+彩色桥接（OrbbecSDK v1.10.37）：同时开 Color + Depth 并做深度→彩色对齐，
// 使每个彩色像素 (u,v) 的 depth 与 color 一一对应（RGB-D 像素→基座三维定位用）。
// --align：sw=软件 ob::Align(OB_STREAM_COLOR)（默认，实测可用）；none=不对齐（仅诊断）。
// 协议（详见 docs/RGBD_VISION.md）：启动先写一行 JSON（ok/protocol/内参/aligned/depth_value_scale），
// 随后连续写小端记录 <4sQQQIIIIf>（48B 头：magic "OBF2", host_ns, depth_ts_us, color_ts_us,
// w,h,color_size,depth_size,depth_value_scale）+ color JPEG + depth z16（depth_mm=raw*scale）。
// 日志一律 stderr；SIGINT/SIGTERM 优雅退出。
// 编译：bash native/build_depth.sh；运行：LD_LIBRARY_PATH=<SDK>/lib native/build/orbbec_depth_bridge
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <unistd.h>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "libobsensor/hpp/Context.hpp"
#include "libobsensor/hpp/Device.hpp"
#include "libobsensor/hpp/Error.hpp"
#include "libobsensor/hpp/Filter.hpp"
#include "libobsensor/hpp/Frame.hpp"
#include "libobsensor/hpp/Pipeline.hpp"
#include "libobsensor/hpp/Sensor.hpp"
#include "libobsensor/hpp/StreamProfile.hpp"

namespace {
volatile std::sig_atomic_t g_stop = 0;  ///< 信号处理只置标志位（async-signal-safe）
void onSignal(int) { g_stop = 1; }

/// 协议输出流。SDK 默认把日志打到 stdout，所以启动时把 fd1 让给协议、进程 stdout 改指 stderr。
FILE *g_out = stdout;

/// 把协议流从进程 stdout 里“摘”出来：dup 出协议管道，再把 fd1 指向 stderr。
bool redirectStdoutToStderr() {
  const int protoFd = ::dup(STDOUT_FILENO);
  if (protoFd < 0) return false;
  if (::dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
    ::close(protoFd);
    return false;
  }
  FILE *f = ::fdopen(protoFd, "wb");
  if (!f) {
    ::close(protoFd);
    return false;
  }
  g_out = f;
  return true;
}

void logMsg(const char *level, const std::string &msg) {
  std::fprintf(stderr, "[orbbec_depth_bridge][%s] %s\n", level, msg.c_str());
  std::fflush(stderr);
}

/// CLOCK_MONOTONIC 纳秒（与 Python time.monotonic_ns() 同一时钟源）
uint64_t monotonicNs() {
  struct timespec ts {};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

/// 帧头：小端、无对齐填充，共 48 字节（对应 Python struct "<4sQQQIIIIf"）
#pragma pack(push, 1)
struct FrameHeader {
  uint32_t magic;               ///< b"OBF2"
  uint64_t host_ns;             ///< 桥收到 frameSet 时刻的 CLOCK_MONOTONIC
  uint64_t depth_ts_us;         ///< 深度帧设备时间戳（微秒，仅留档）
  uint64_t color_ts_us;         ///< 彩色帧设备时间戳（微秒，仅留档）
  uint32_t width;               ///< 彩色（= 对齐后深度）宽
  uint32_t height;              ///< 彩色（= 对齐后深度）高
  uint32_t color_size;          ///< JPEG 字节数
  uint32_t depth_size;          ///< 深度 payload 字节数（= width*height*2）
  float depth_value_scale;      ///< depth_mm = raw_u16 * scale
};
#pragma pack(pop)
static_assert(sizeof(FrameHeader) == 48, "帧头必须是 48 字节");
constexpr uint32_t kMagic = 0x3246424F;  // 小端写出即 'O''B''F''2'

struct Options {
  int width = 640;
  int height = 480;
  int fps = 30;
  int quality = 95;
  std::string align = "sw";  // sw | none
  std::string serial;        // 按序列号选相机（多相机时用）
  bool listDevices = false;  // 只列出设备 JSON 后退出
};

/// 解析并校验命令行参数；非法时抛 std::invalid_argument
Options parseArgs(int argc, char **argv) {
  Options opt;
  const auto val = [&](int &i) -> std::string {
    if (i + 1 >= argc) throw std::invalid_argument("参数缺少取值: " + std::string(argv[i]));
    return argv[++i];
  };
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--width") {
      opt.width = std::stoi(val(i));
    } else if (a == "--height") {
      opt.height = std::stoi(val(i));
    } else if (a == "--fps") {
      opt.fps = std::stoi(val(i));
    } else if (a == "--quality") {
      opt.quality = std::stoi(val(i));
    } else if (a == "--align") {
      opt.align = val(i);
    } else if (a == "--serial") {
      opt.serial = val(i);
    } else if (a == "--list") {
      opt.listDevices = true;
    } else if (a == "--help" || a == "-h") {
      std::printf("用法: orbbec_depth_bridge [--width W] [--height H] [--fps F] "
                  "[--quality 95] [--align sw|none] [--serial SN] [--list]\n");
      std::exit(0);
    } else {
      throw std::invalid_argument("未知参数: " + a);
    }
  }
  if (opt.width <= 0 || opt.height <= 0) throw std::invalid_argument("width/height 必须为正");
  if (opt.fps <= 0 || opt.fps > 240) throw std::invalid_argument("fps 越界(1..240)");
  if (opt.quality < 1 || opt.quality > 100) throw std::invalid_argument("quality 越界(1..100)");
  if (opt.align != "sw" && opt.align != "none")
    throw std::invalid_argument("align 只支持 sw/none");
  return opt;
}

const char *formatName(OBFormat f) {
  switch (f) {
    case OB_FORMAT_YUYV:
    case OB_FORMAT_YUY2: return "YUYV";
    case OB_FORMAT_UYVY: return "UYVY";
    case OB_FORMAT_NV12: return "NV12";
    case OB_FORMAT_NV21: return "NV21";
    case OB_FORMAT_MJPG: return "MJPG";
    case OB_FORMAT_Y16: return "Y16";
    case OB_FORMAT_Y8: return "Y8";
    case OB_FORMAT_RGB: return "RGB";
    case OB_FORMAT_BGR: return "BGR";
    case OB_FORMAT_BGRA: return "BGRA";
    case OB_FORMAT_RGBA: return "RGBA";
    case OB_FORMAT_I420: return "I420";
    default: return "OTHER";
  }
}

/// 畸变模型名（v1.10.37 的 VideoStreamProfile 不暴露枚举，按系数是否全零判定）
std::string distortionModelName(const OBCameraDistortion &d) {
  const bool allZero = d.k1 == 0 && d.k2 == 0 && d.k3 == 0 && d.k4 == 0 && d.k5 == 0 && d.k6 == 0 &&
                       d.p1 == 0 && d.p2 == 0;
  return allZero ? "None" : "Brown Conrady";
}

std::string jsonEscape(const std::string &s) {
  std::string out;
  for (char c : s) {
    if (c == '"' || c == '\\') {
      out.push_back('\\');
      out.push_back(c);
    } else {
      out.push_back(static_cast<unsigned char>(c) < 0x20 ? ' ' : c);
    }
  }
  return out;
}

/// profile 打分：分辨率优先，其次帧率（等距优先不低于请求值），最后按格式偏好；
/// depthWanted 时只接受 16bit 深度原始格式（DaBai DC1 实测为 Y11，SDK 解包成 Y16）。
long long profileCost(const std::shared_ptr<ob::VideoStreamProfile> &vp, const Options &opt,
                      bool depthWanted) {
  const OBFormat f = vp->format();
  int pref = 1000;
  if (depthWanted) {  // 深度原始格式（DaBai DC1=Y11，SDK 解包为 Y16）；对齐后每帧再校验 Y16
    switch (f) {
      case OB_FORMAT_Y16:
      case OB_FORMAT_Z16:
      case OB_FORMAT_Y11:
      case OB_FORMAT_Y12:
      case OB_FORMAT_Y14:
      case OB_FORMAT_Y10:
      case OB_FORMAT_RLE:
      case OB_FORMAT_RW16: pref = 0; break;
      default: return std::numeric_limits<long long>::max();
    }
  } else {
    const OBFormat prefs[] = {OB_FORMAT_RGB,  OB_FORMAT_BGR,  OB_FORMAT_BGRA, OB_FORMAT_RGBA,
                              OB_FORMAT_YUYV, OB_FORMAT_UYVY, OB_FORMAT_MJPG};
    for (size_t i = 0; i < sizeof(prefs) / sizeof(prefs[0]); ++i)
      if (prefs[i] == f) pref = static_cast<int>(i);
  }
  const long long dw = std::llabs(static_cast<long long>(vp->width()) - opt.width);
  const long long dh = std::llabs(static_cast<long long>(vp->height()) - opt.height);
  const long long df = std::llabs(static_cast<long long>(vp->fps()) - opt.fps);
  return (dw + dh) * 1000000LL + df * 1000LL + pref +
         (static_cast<int>(vp->fps()) >= opt.fps ? 0 : 500);
}

/// 在 profile 列表里挑最接近请求值的视频 profile；找不到抛 runtime_error。
std::shared_ptr<ob::VideoStreamProfile> pickProfile(
    const std::shared_ptr<ob::StreamProfileList> &list, const Options &opt, bool depthWanted,
    std::string &note, const char *label) {
  std::shared_ptr<ob::VideoStreamProfile> best;
  long long bestCost = std::numeric_limits<long long>::max();
  for (uint32_t i = 0; i < list->count(); ++i) {
    auto p = list->getProfile(i);
    if (!p || !p->is<ob::VideoStreamProfile>()) continue;
    auto vp = p->as<ob::VideoStreamProfile>();
    const long long cost = profileCost(vp, opt, depthWanted);
    if (cost < bestCost) {
      bestCost = cost;
      best = vp;
    }
  }
  if (!best) throw std::runtime_error(std::string("设备没有可用的 ") + label + " profile");
  if (best->width() != static_cast<uint32_t>(opt.width) ||
      best->height() != static_cast<uint32_t>(opt.height)) {
    if (!note.empty()) note += "；";
    note += std::string(label) + " 请求 " + std::to_string(opt.width) + "x" +
            std::to_string(opt.height) + " 不支持，选用 " + std::to_string(best->width()) + "x" +
            std::to_string(best->height());
  }
  if (best->fps() != static_cast<uint32_t>(opt.fps)) {
    if (!note.empty()) note += "；";
    note += std::string(label) + " 请求 " + std::to_string(opt.fps) + "fps 不支持，选用 " +
            std::to_string(best->fps());
  }
  return best;
}

/// 把 SDK 彩色帧统一转成 BGR8 cv::Mat
cv::Mat colorToBgr(const std::shared_ptr<ob::ColorFrame> &frame) {
  const int w = static_cast<int>(frame->width());
  const int h = static_cast<int>(frame->height());
  void *data = frame->data();
  if (!data) throw std::runtime_error("彩色帧数据为空指针");
  switch (frame->format()) {
    case OB_FORMAT_RGB: {
      cv::Mat bgr;
      cv::cvtColor(cv::Mat(h, w, CV_8UC3, data), bgr, cv::COLOR_RGB2BGR);
      return bgr;
    }
    case OB_FORMAT_BGR: return cv::Mat(h, w, CV_8UC3, data).clone();
    case OB_FORMAT_BGRA: {
      cv::Mat bgr;
      cv::cvtColor(cv::Mat(h, w, CV_8UC4, data), bgr, cv::COLOR_BGRA2BGR);
      return bgr;
    }
    case OB_FORMAT_RGBA: {
      cv::Mat bgr;
      cv::cvtColor(cv::Mat(h, w, CV_8UC4, data), bgr, cv::COLOR_RGBA2BGR);
      return bgr;
    }
    case OB_FORMAT_YUYV:
    case OB_FORMAT_YUY2: {
      cv::Mat bgr;
      cv::cvtColor(cv::Mat(h, w, CV_8UC2, data), bgr, cv::COLOR_YUV2BGR_YUYV);
      return bgr;
    }
    case OB_FORMAT_UYVY: {
      cv::Mat bgr;
      cv::cvtColor(cv::Mat(h, w, CV_8UC2, data), bgr, cv::COLOR_YUV2BGR_UYVY);
      return bgr;
    }
    case OB_FORMAT_MJPG: {
      cv::Mat raw(1, static_cast<int>(frame->dataSize()), CV_8UC1, data);
      cv::Mat bgr = cv::imdecode(raw, cv::IMREAD_COLOR);
      if (bgr.empty()) throw std::runtime_error("MJPG 帧解码失败");
      return bgr;
    }
    default:
      throw std::runtime_error(std::string("不支持的彩色帧格式: ") + formatName(frame->format()));
  }
}

/// 写内参 JSON 片段（含 width/height/fx/fy/cx/cy）
std::string intrinsicsJson(const OBCameraIntrinsic &i) {
  char buf[256];
  std::snprintf(buf, sizeof(buf), "{\"width\":%u,\"height\":%u,\"fx\":%.9g,\"fy\":%.9g,"
                "\"cx\":%.9g,\"cy\":%.9g}", i.width, i.height, i.fx, i.fy, i.cx, i.cy);
  return buf;
}

/// 写畸变 JSON 片段
std::string distortionJson(const OBCameraDistortion &d, const std::string &model) {
  char buf[320];
  std::snprintf(buf, sizeof(buf), "{\"model\":\"%s\",\"k1\":%.9g,\"k2\":%.9g,\"k3\":%.9g,"
                "\"k4\":%.9g,\"k5\":%.9g,\"k6\":%.9g,\"p1\":%.9g,\"p2\":%.9g}",
                model.c_str(), d.k1, d.k2, d.k3, d.k4, d.k5, d.k6, d.p1, d.p2);
  return buf;
}

/// 从 frameset 里取彩色帧与深度帧；任何一个缺失返回 false。
bool takeFrames(const std::shared_ptr<ob::FrameSet> &fs, std::shared_ptr<ob::ColorFrame> &color,
                std::shared_ptr<ob::DepthFrame> &depth) {
  if (!fs) return false;
  color = fs->colorFrame();
  depth = fs->depthFrame();
  return color && depth;
}

/// 列出所有 Orbbec 设备（JSON 到 stdout；需在 stdout 重定向前调用）
int listDevicesAndExit() {
  ob::Context::setLoggerToConsole(OB_LOG_SEVERITY_ERROR);
  try {
    ob::Context ctx;
    auto devList = ctx.queryDeviceList();
    const uint32_t n = devList ? devList->deviceCount() : 0;
    std::string js = "{\"ok\":true,\"devices\":[";
    for (uint32_t i = 0; i < n; ++i) {
      std::string nm = "unknown", sn = "unknown", fw = "unknown";
      try {
        auto d = devList->getDevice(i);
        if (auto info = d->getDeviceInfo()) {
          nm = info->name() ? info->name() : nm;
          sn = info->serialNumber() ? info->serialNumber() : sn;
          fw = info->firmwareVersion() ? info->firmwareVersion() : fw;
        }
      } catch (...) {
      }
      if (i) js += ",";
      js += "{\"index\":" + std::to_string(i) + ",\"name\":\"" + jsonEscape(nm) +
            "\",\"serial\":\"" + jsonEscape(sn) + "\",\"firmware\":\"" + jsonEscape(fw) +
            "\"}";
    }
    js += "]}";
    std::printf("%s\n", js.c_str());
    std::fflush(stdout);
  } catch (const std::exception &e) {
    std::printf("{\"ok\":false,\"error\":\"%s\"}\n", jsonEscape(e.what()).c_str());
    std::fflush(stdout);
    return 1;
  }
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  Options opt;
  try {
    opt = parseArgs(argc, argv);
  } catch (const std::exception &e) {
    std::fprintf(g_out, "{\"ok\":false,\"error\":\"参数解析失败: %s\"}\n",
                 jsonEscape(e.what()).c_str());
    std::fflush(g_out);
    return 2;
  }
  if (opt.listDevices) return listDevicesAndExit();
  // 必须在创建 Pipeline/Context 之前改道 SDK 日志，否则启动日志会混进 stdout
  if (!redirectStdoutToStderr()) {
    std::fprintf(stderr, "[orbbec_depth_bridge][fatal] stdout 重定向失败\n");
    return 1;
  }
  ob::Context::setLoggerToConsole(OB_LOG_SEVERITY_WARN);
  struct sigaction sa {};
  sa.sa_handler = onSignal;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGINT, &sa, nullptr); sigaction(SIGTERM, &sa, nullptr);  // 只置退出标志
  std::signal(SIGPIPE, SIG_IGN);  // 客户端先退出时让 fwrite 返回错误而不是被 SIGPIPE 杀死

  try {
    // 按序列号选设备（多相机必需）；--list 只列设备后退出
    std::shared_ptr<ob::Context> devCtx;
    std::shared_ptr<ob::Pipeline> pipeHolder;
    if (opt.listDevices || !opt.serial.empty()) {
      devCtx = std::make_shared<ob::Context>();
      auto devList = devCtx->queryDeviceList();
      const uint32_t n = devList ? devList->deviceCount() : 0;
      std::shared_ptr<ob::Device> chosenDev;
      for (uint32_t i = 0; i < n; ++i) {
        try {
          auto d = devList->getDevice(i);
          if (!d) continue;
          std::string sn;
          if (auto info = d->getDeviceInfo())
            sn = info->serialNumber() ? info->serialNumber() : "";
          if (sn == opt.serial) {
            chosenDev = d;
            break;
          }
        } catch (...) {
        }
      }
      if (!chosenDev) throw std::runtime_error("找不到序列号为 " + opt.serial + " 的相机");
      pipeHolder = std::make_shared<ob::Pipeline>(chosenDev);
    } else {
      pipeHolder = std::make_shared<ob::Pipeline>();
    }
    ob::Pipeline &pipe = *pipeHolder;
    std::string note;
    auto colorProfile = pickProfile(pipe.getStreamProfileList(OB_SENSOR_COLOR), opt, false, note,
                                    "Color");
    const bool swAlign = (opt.align == "sw");
    auto depthProfile = pickProfile(pipe.getStreamProfileList(OB_SENSOR_DEPTH), opt, true, note,
                                    "Depth");
    logMsg("info", "Color " + std::to_string(colorProfile->width()) + "x" +
                       std::to_string(colorProfile->height()) + "@" +
                       std::to_string(colorProfile->fps()) + "fps fmt=" +
                       formatName(colorProfile->format()) + " | Depth " +
                       std::to_string(depthProfile->width()) + "x" +
                       std::to_string(depthProfile->height()) + " | align=" + opt.align);

    auto config = std::make_shared<ob::Config>();
    config->enableStream(colorProfile);
    config->enableStream(depthProfile);
    pipe.start(config);

    // 以“实际已使能的 profile”为准回读内参/分辨率
    const OBCameraIntrinsic colorIntr = colorProfile->getIntrinsic();
    const OBCameraDistortion colorDist = colorProfile->getDistortion();
    const OBCameraIntrinsic depthIntr = depthProfile->getIntrinsic();
    const OBCameraDistortion depthDist = depthProfile->getDistortion();
    const std::string colorDistModel = distortionModelName(colorDist);
    const std::string depthDistModel = distortionModelName(depthDist);
    const uint32_t outW = colorProfile->width();
    const uint32_t outH = colorProfile->height();
    std::string devName = "unknown", devSerial = "unknown", devFw = "unknown";
    if (auto dev = pipe.getDevice()) {
      if (auto info = dev->getDeviceInfo()) {
        devName = info->name() ? info->name() : "unknown";
        devSerial = info->serialNumber() ? info->serialNumber() : "unknown";
        devFw = info->firmwareVersion() ? info->firmwareVersion() : "unknown";
      }
    }

    // 软件对齐过滤器：把 depth 重投影到彩色像素坐标（之后每帧都用它）
    std::unique_ptr<ob::Align> aligner;
    if (swAlign) {
      aligner = std::make_unique<ob::Align>(OB_STREAM_COLOR);
      logMsg("info", "已创建软件 Align(OB_STREAM_COLOR) 过滤器");
    }

    // 先取一帧确认对齐成立并读出 depth_value_scale，再写启动 JSON
    std::shared_ptr<ob::FrameSet> firstSet;
    std::shared_ptr<ob::ColorFrame> firstColor;
    std::shared_ptr<ob::DepthFrame> firstDepth;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(12);
    bool aligned = false;
    while (std::chrono::steady_clock::now() < deadline) {
      auto fs = pipe.waitForFrames(500);
      if (!fs) continue;
      std::shared_ptr<ob::Frame> processed = fs;
      if (aligner) processed = aligner->process(fs);
      auto outSet = processed->is<ob::FrameSet>() ? processed->as<ob::FrameSet>() : nullptr;
      if (!takeFrames(outSet, firstColor, firstDepth)) continue;
      aligned = firstDepth->width() == outW && firstDepth->height() == outH &&
                firstDepth->dataSize() == outW * outH * 2;
      if (!aligned && swAlign) continue;  // 软件对齐理应同尺寸，拿到异常帧就继续等
      firstSet = outSet;
      break;
    }
    if (!firstSet || !firstColor || !firstDepth) throw std::runtime_error("启动后 12s 内未取到彩色+深度帧对");
    if (!aligned && opt.align != "none")
      throw std::runtime_error(
          "深度对齐后尺寸与彩色不一致（depth=" + std::to_string(firstDepth->width()) + "x" +
          std::to_string(firstDepth->height()) + "，color=" + std::to_string(outW) + "x" +
          std::to_string(outH) + "），该设备不支持该对齐方式");
    const float valueScale = firstDepth->getValueScale();

    std::fprintf(
        g_out,
        "{\"ok\":true,\"protocol\":\"OBF2\",\"header_bytes\":48,\"width\":%u,\"height\":%u,"
        "\"fps\":%u,\"format\":\"%s\",\"quality\":%d,\"aligned\":%s,\"align\":\"%s\","
        "\"align_to\":\"color\",\"depth_value_scale\":%.9g,\"payload\":{\"color\":\"%s\","
        "\"depth\":\"z16_le\"},\"requested\":{\"width\":%d,\"height\":%d,\"fps\":%d},"
        "\"resolution_note\":\"%s\",\"device\":{\"name\":\"%s\",\"serial\":\"%s\","
        "\"firmware\":\"%s\"},\"color\":{\"width\":%u,\"height\":%u,\"fps\":%u,\"format\":\"%s\"},"
        "\"depth\":{\"width\":%u,\"height\":%u,\"fps\":%u,\"format\":\"%s\"},"
        "\"intrinsics\":%s,\"distortion\":%s,\"color_intrinsics\":%s,\"color_distortion\":%s,"
        "\"depth_intrinsics\":%s,\"depth_distortion\":%s}\n",
        outW, outH, colorProfile->fps(), "jpeg", opt.quality,
        aligned ? "true" : "false", opt.align.c_str(), valueScale,
        "jpeg", opt.width, opt.height, opt.fps,
        jsonEscape(note).c_str(), jsonEscape(devName).c_str(), jsonEscape(devSerial).c_str(),
        jsonEscape(devFw).c_str(), colorProfile->width(), colorProfile->height(),
        colorProfile->fps(), formatName(colorProfile->format()), firstDepth->width(),
        firstDepth->height(), depthProfile->fps(), formatName(firstDepth->format()),
        intrinsicsJson(colorIntr).c_str(), distortionJson(colorDist, colorDistModel).c_str(),
        intrinsicsJson(colorIntr).c_str(), distortionJson(colorDist, colorDistModel).c_str(),
        intrinsicsJson(depthIntr).c_str(), distortionJson(depthDist, depthDistModel).c_str());

    std::fflush(g_out);
    logMsg("info", "已启动 " + std::to_string(outW) + "x" + std::to_string(outH) +
                       " 对齐=" + (aligned ? "是" : "否") + " scale=" +
                       std::to_string(valueScale) + " 设备=" + devName);

    const std::vector<int> jpegParams = {cv::IMWRITE_JPEG_QUALITY, opt.quality};
    uint64_t frames = 0;
    uint32_t errors = 0;
    std::shared_ptr<ob::FrameSet> frameset = firstSet;  // 首帧先发送，不浪费
    while (!g_stop) {
      std::shared_ptr<ob::Frame> processed;
      std::shared_ptr<ob::FrameSet> outSet;
      std::shared_ptr<ob::ColorFrame> colorFrame;
      std::shared_ptr<ob::DepthFrame> depthFrame;
      if (frameset) {  // 首帧已就绪
        processed = frameset;
        frameset.reset();
      } else {
        auto raw = pipe.waitForFrames(500);  // 500ms 超时仅用于周期性检查退出标志
        if (!raw) continue;
        try {
          processed = aligner ? aligner->process(raw) : raw;
        } catch (const std::exception &e) {
          if (++errors <= 5) logMsg("warn", std::string("对齐失败: ") + e.what());
          continue;
        }
      }
      if (!processed || !processed->is<ob::FrameSet>()) continue;
      outSet = processed->as<ob::FrameSet>();
      if (!takeFrames(outSet, colorFrame, depthFrame)) continue;
      if (depthFrame->width() != outW || depthFrame->height() != outH ||
          depthFrame->dataSize() != outW * outH * 2) {
        if (++errors <= 5) logMsg("warn", "深度帧尺寸与彩色不一致，已丢弃");
        continue;
      }
      if (depthFrame->format() != OB_FORMAT_Y16) {
        if (++errors <= 5)
          logMsg("warn", "深度帧格式非 Y16: " + std::string(formatName(depthFrame->format())));
        continue;
      }

      const uint64_t hostNs = monotonicNs();
      cv::Mat bgr;
      std::vector<unsigned char> jpeg;
      try {
        bgr = colorToBgr(colorFrame);
        if (!cv::imencode(".jpg", bgr, jpeg, jpegParams))
          throw std::runtime_error("JPEG 编码失败");
      } catch (const std::exception &e) {
        if (++errors <= 5) logMsg("error", std::string("帧转换失败: ") + e.what());
        continue;
      }

      FrameHeader hdr{kMagic, hostNs, depthFrame->timeStampUs(), colorFrame->timeStampUs(),
                      outW, outH, static_cast<uint32_t>(jpeg.size()),
                      depthFrame->dataSize(), depthFrame->getValueScale()};
      if (std::fwrite(&hdr, sizeof(hdr), 1, g_out) != 1 ||
          std::fwrite(jpeg.data(), 1, hdr.color_size, g_out) != hdr.color_size ||
          std::fwrite(depthFrame->data(), 1, hdr.depth_size, g_out) != hdr.depth_size) {
        logMsg("warn", "stdout 写入失败（客户端可能已关闭管道），退出");
        break;
      }
      std::fflush(g_out);
      ++frames;
    }

    pipe.stop();
    logMsg("info", "已退出，共推送 " + std::to_string(frames) + " 帧" +
                       (errors ? ("，异常/丢弃 " + std::to_string(errors) + " 帧") : ""));
    return 0;
  } catch (const ob::Error &e) {
    std::fprintf(g_out, "{\"ok\":false,\"error\":\"OrbbecSDK 异常: %s | %s\"}\n",
                 jsonEscape(e.getMessage()).c_str(), jsonEscape(e.getName()).c_str());
    std::fflush(g_out);
    logMsg("error", std::string("OrbbecSDK 异常: ") + e.getMessage());
    return 1;
  } catch (const std::exception &e) {
    std::fprintf(g_out, "{\"ok\":false,\"error\":\"%s\"}\n", jsonEscape(e.what()).c_str());
    std::fflush(g_out);
    logMsg("error", e.what());
    return 1;
  }
}
