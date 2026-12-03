// Orbbec 相机桥接（OrbbecSDK v1.10.37）：打开 Color 流 -> stdout 内参 JSON + 二进制帧记录
//
// 协议（详见 docs/CONTRACT.md）：
//   1) 启动成功先向 stdout 写一行 JSON（\n 结尾）：
//      {"ok":true,"width":W,"height":H,"fps":F,"format":"jpeg","intrinsics":{...},"distortion":{...}}
//   2) 之后连续写小端记录 <4sQQIII> = magic "OBF1", host_ns, dev_ts_us, w, h, n，紧跟 n 字节 payload
//   3) 日志一律 stderr；SIGINT/SIGTERM 优雅退出
//
// 编译：bash native/build.sh（产物 native/build/orbbec_bridge）
// 运行：LD_LIBRARY_PATH=<SDK>/lib native/build/orbbec_bridge --width 640 --height 480 --fps 30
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
#include "libobsensor/hpp/Frame.hpp"
#include "libobsensor/hpp/Pipeline.hpp"
#include "libobsensor/hpp/Sensor.hpp"
#include "libobsensor/hpp/StreamProfile.hpp"

namespace {
volatile std::sig_atomic_t g_stop = 0;  ///< 信号处理只置标志位（async-signal-safe）
void onSignal(int) { g_stop = 1; }

/// 协议输出流。SDK 默认把日志打到 stdout，所以启动时会把 fd1 让给协议、
/// 把进程的 stdout 改指向 stderr；协议数据改由 g_out（原 stdout 管道的副本）写出。
FILE *g_out = stdout;

/// 把协议流从进程 stdout 里“摘”出来：dup 出协议管道，再把 fd1 指向 stderr，
/// 这样 OrbbecSDK/OpenCV 打到 stdout 的日志全部变成 stderr，不再污染二进制协议。
/// 返回 false 表示重定向失败。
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
  std::fprintf(stderr, "[orbbec_bridge][%s] %s\n", level, msg.c_str());
  std::fflush(stderr);
}

/// CLOCK_MONOTONIC 纳秒（与 Python time.monotonic_ns() 同一时钟源）
uint64_t monotonicNs() {
  struct timespec ts {};
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

/// 帧头：小端、无对齐填充，共 32 字节
#pragma pack(push, 1)
struct FrameHeader {
  uint32_t magic;      ///< b"OBF1" 按小端解释
  uint64_t host_ns;    ///< 桥接收到帧时刻的 CLOCK_MONOTONIC
  uint64_t dev_ts_us;  ///< 设备时间戳（微秒），仅留档
  uint32_t width;
  uint32_t height;
  uint32_t size;  ///< payload 字节数
};
#pragma pack(pop)
static_assert(sizeof(FrameHeader) == 32, "帧头必须是 32 字节");
constexpr uint32_t kMagic = 0x3146424F;  // 小端写出即 'O''B''F''1'

struct Options {
  int width = 640;
  int height = 480;
  int fps = 30;
  std::string format = "jpeg";  // jpeg | bgr
  int quality = 95;
  bool verbose = false;
  std::string serial;        // 按序列号选相机（多相机时用）
  bool listDevices = false;  // 只列出设备 JSON 后退出
};

void printUsage() {
  std::printf("用法: orbbec_bridge [--width W] [--height H] [--fps F] [--format jpeg|bgr] "
              "[--quality 95] [--serial SN] [--list] [--verbose]\n");
}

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
    } else if (a == "--format") {
      opt.format = val(i);
    } else if (a == "--quality") {
      opt.quality = std::stoi(val(i));
    } else if (a == "--verbose") {
      opt.verbose = true;
    } else if (a == "--serial") {
      opt.serial = val(i);
    } else if (a == "--list") {
      opt.listDevices = true;
    } else if (a == "--help" || a == "-h") {
      printUsage();
      std::exit(0);
    } else {
      throw std::invalid_argument("未知参数: " + a);
    }
  }
  if (opt.width <= 0 || opt.height <= 0) throw std::invalid_argument("width/height 必须为正");
  if (opt.fps <= 0 || opt.fps > 240) throw std::invalid_argument("fps 越界(1..240)");
  if (opt.quality < 1 || opt.quality > 100) throw std::invalid_argument("quality 越界(1..100)");
  if (opt.format != "jpeg" && opt.format != "bgr")
    throw std::invalid_argument("format 只支持 jpeg 或 bgr");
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

/// 畸变模型名：OrbbecSDK v1.10.37 的 VideoStreamProfile 只暴露系数、不暴露枚举；
/// 这里按 SDK 头文件文档（getDistortion 即 Brown 模型）并结合系数是否全零给出最近似命名。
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

/// 挑最接近 (width,height,fps) 的 profile：分辨率优先，其次帧率，最后按格式偏好
std::shared_ptr<ob::VideoStreamProfile> pickProfile(
    const std::shared_ptr<ob::StreamProfileList> &list, const Options &opt, std::string &note) {
  // 原始未压缩格式优先（避免 MJPG 二次解码/重编码带来的额外损失与开销）
  const OBFormat prefs[] = {OB_FORMAT_RGB,  OB_FORMAT_BGR,  OB_FORMAT_BGRA, OB_FORMAT_RGBA,
                            OB_FORMAT_YUYV, OB_FORMAT_UYVY, OB_FORMAT_MJPG};
  auto prefRank = [&](OBFormat f) -> int {
    for (size_t i = 0; i < sizeof(prefs) / sizeof(prefs[0]); ++i)
      if (prefs[i] == f) return static_cast<int>(i);
    return 1000;
  };
  std::shared_ptr<ob::VideoStreamProfile> best;
  long long bestCost = std::numeric_limits<long long>::max();
  for (uint32_t i = 0; i < list->count(); ++i) {
    auto p = list->getProfile(i);
    if (!p || !p->is<ob::VideoStreamProfile>()) continue;
    auto vp = p->as<ob::VideoStreamProfile>();
    const long long dw = std::llabs(static_cast<long long>(vp->width()) - opt.width);
    const long long dh = std::llabs(static_cast<long long>(vp->height()) - opt.height);
    const long long df = std::llabs(static_cast<long long>(vp->fps()) - opt.fps);
    // 等距时优先不低于请求值的帧率（640x480 只有 20/30 fps，请求 25 应选 30 而不是 20）
    const long long cost = (dw + dh) * 1000000LL + df * 1000LL + prefRank(vp->format()) +
                           (static_cast<int>(vp->fps()) >= opt.fps ? 0 : 500);
    if (cost < bestCost) {
      bestCost = cost;
      best = vp;
    }
  }
  if (!best) throw std::runtime_error("设备没有可用的 Color 视频 profile");
  if (best->width() != static_cast<uint32_t>(opt.width) ||
      best->height() != static_cast<uint32_t>(opt.height))
    note = "请求分辨率 " + std::to_string(opt.width) + "x" + std::to_string(opt.height) +
           " 不被支持，自动选用最接近的 " + std::to_string(best->width()) + "x" +
           std::to_string(best->height());
  if (best->fps() != static_cast<uint32_t>(opt.fps)) {
    if (!note.empty()) note += "；";
    note += "请求帧率 " + std::to_string(opt.fps) + " 不被支持，自动选用最接近的 " +
            std::to_string(best->fps());
  }
  return best;
}

/// 把 SDK 帧统一转成 BGR8 cv::Mat（不支持的格式抛 runtime_error）
cv::Mat toBgr(const std::shared_ptr<ob::ColorFrame> &frame) {
  const int w = static_cast<int>(frame->width());
  const int h = static_cast<int>(frame->height());
  void *data = frame->data();
  if (!data) throw std::runtime_error("帧数据为空指针");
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
      throw std::runtime_error(std::string("不支持的 Color 帧格式: ") + formatName(frame->format()));
  }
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
    std::fprintf(stderr, "[orbbec_bridge][fatal] stdout 重定向失败\n");
    return 1;
  }
  ob::Context::setLoggerToConsole(opt.verbose ? OB_LOG_SEVERITY_INFO : OB_LOG_SEVERITY_WARN);
  // 信号：只置标志位，主循环负责清理设备
  struct sigaction sa {};
  sa.sa_handler = onSignal;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGINT, &sa, nullptr);
  sigaction(SIGTERM, &sa, nullptr);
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
    auto chosen = pickProfile(pipe.getStreamProfileList(OB_SENSOR_COLOR), opt, note);
    logMsg("info", "选中 profile: " + std::to_string(chosen->width()) + "x" +
                       std::to_string(chosen->height()) + "@" + std::to_string(chosen->fps()) +
                       "fps fmt=" + formatName(chosen->format()) +
                       (note.empty() ? "" : (" | " + note)));
    auto config = std::make_shared<ob::Config>();
    config->enableStream(chosen);
    pipe.start(config);

    // 以“实际已使能的 profile”为准回读内参/分辨率/帧率，保证汇报的是真值
    auto enabled = pipe.getEnabledStreamProfileList()->getProfile(0)->as<ob::VideoStreamProfile>();
    const OBCameraIntrinsic intr = enabled->getIntrinsic();
    const OBCameraDistortion dist = enabled->getDistortion();
    const uint32_t outW = enabled->width();
    const uint32_t outH = enabled->height();
    const std::string srcFmt = formatName(enabled->format());
    const std::string modelName = distortionModelName(dist);
    std::string devName = "unknown", devSerial = "unknown", devFw = "unknown";
    if (auto dev = pipe.getDevice()) {
      if (auto info = dev->getDeviceInfo()) {
        devName = info->name() ? info->name() : "unknown";
        devSerial = info->serialNumber() ? info->serialNumber() : "unknown";
        devFw = info->firmwareVersion() ? info->firmwareVersion() : "unknown";
      }
    }

    std::fprintf(
        g_out,
        "{\"ok\":true,\"width\":%u,\"height\":%u,\"fps\":%u,\"format\":\"%s\","
        "\"source_format\":\"%s\",\"quality\":%d,\"requested\":{\"width\":%d,\"height\":%d,"
        "\"fps\":%d},\"resolution_note\":\"%s\","
        "\"device\":{\"name\":\"%s\",\"serial\":\"%s\",\"firmware\":\"%s\"},"
        "\"intrinsics\":{\"width\":%u,\"height\":%u,\"fx\":%.9g,\"fy\":%.9g,\"cx\":%.9g,"
        "\"cy\":%.9g},"
        "\"distortion\":{\"model\":\"%s\",\"k1\":%.9g,\"k2\":%.9g,\"k3\":%.9g,\"k4\":%.9g,"
        "\"k5\":%.9g,\"k6\":%.9g,\"p1\":%.9g,\"p2\":%.9g}}\n",
        outW, outH, enabled->fps(), opt.format.c_str(), srcFmt.c_str(), opt.quality, opt.width,
        opt.height, opt.fps, jsonEscape(note).c_str(), jsonEscape(devName).c_str(),
        jsonEscape(devSerial).c_str(), jsonEscape(devFw).c_str(), outW, outH, intr.fx, intr.fy,
        intr.cx, intr.cy, modelName.c_str(), dist.k1, dist.k2, dist.k3, dist.k4, dist.k5, dist.k6,
        dist.p1, dist.p2);
    std::fflush(g_out);
    logMsg("info", "内参: fx=" + std::to_string(intr.fx) + " fy=" + std::to_string(intr.fy) +
                       " cx=" + std::to_string(intr.cx) + " cy=" + std::to_string(intr.cy) +
                       " | 畸变模型=" + modelName + " | 设备=" + devName + " SN=" + devSerial);
    logMsg("info", "开始推流；Ctrl-C / SIGTERM 优雅退出");

    const std::vector<int> jpegParams = {cv::IMWRITE_JPEG_QUALITY, opt.quality};
    uint64_t frames = 0;
    uint32_t encodeErrors = 0;
    while (!g_stop) {
      std::shared_ptr<ob::FrameSet> frameset;
      try {
        frameset = pipe.waitForFrames(500);  // 500ms 超时仅用于周期性检查退出标志
      } catch (const ob::Error &e) {
        logMsg("warn", std::string("waitForFrames 异常: ") + e.getMessage());
        continue;
      }
      if (!frameset) continue;  // 超时：仅用于周期性检查退出标志
      auto colorFrame = frameset->colorFrame();
      if (!colorFrame) continue;

      const uint64_t hostNs = monotonicNs();
      cv::Mat bgr;
      std::vector<unsigned char> jpeg;
      try {
        bgr = toBgr(colorFrame);
        if (opt.format == "jpeg" && !cv::imencode(".jpg", bgr, jpeg, jpegParams))
          throw std::runtime_error("JPEG 编码失败");
      } catch (const std::exception &e) {
        if (++encodeErrors <= 5) logMsg("error", std::string("帧转换失败: ") + e.what());
        continue;
      }

      FrameHeader hdr{};
      hdr.magic = kMagic;
      hdr.host_ns = hostNs;
      hdr.dev_ts_us = colorFrame->timeStampUs();
      hdr.width = static_cast<uint32_t>(bgr.cols);
      hdr.height = static_cast<uint32_t>(bgr.rows);
      hdr.size = opt.format == "jpeg" ? static_cast<uint32_t>(jpeg.size())
                                      : static_cast<uint32_t>(bgr.total() * bgr.elemSize());
      const void *payload = opt.format == "jpeg" ? static_cast<const void *>(jpeg.data()) : bgr.data;
      if (std::fwrite(&hdr, sizeof(hdr), 1, g_out) != 1 ||
          std::fwrite(payload, 1, hdr.size, g_out) != hdr.size) {
        logMsg("warn", "stdout 写入失败（客户端可能已关闭管道），退出");
        break;
      }
      std::fflush(g_out);
      ++frames;
    }

    pipe.stop();
    logMsg("info", "已退出，共推送 " + std::to_string(frames) + " 帧" +
                       (encodeErrors ? ("，编码失败 " + std::to_string(encodeErrors) + " 帧") : ""));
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
