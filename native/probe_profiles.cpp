// 临时探针：枚举 DaBai DC1 的 Color 流 profile、内参、畸变与设备信息（不属于正式产物）
#include <cstdio>
#include <memory>

#include "libobsensor/hpp/Context.hpp"
#include "libobsensor/hpp/Device.hpp"
#include "libobsensor/hpp/Error.hpp"
#include "libobsensor/hpp/Pipeline.hpp"
#include "libobsensor/hpp/Sensor.hpp"
#include "libobsensor/hpp/StreamProfile.hpp"

static const char *fmtName(OBFormat f) {
  switch (f) {
    case OB_FORMAT_YUYV: return "YUYV";
    case OB_FORMAT_YUY2: return "YUY2";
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

int main() try {
  ob::Context ctx;
  auto devices = ctx.queryDeviceList();
  printf("device_count=%u\n", devices->deviceCount());
  for (uint32_t i = 0; i < devices->deviceCount(); ++i) {
    auto info = devices->getDevice(i)->getDeviceInfo();
    printf("dev[%u] name=%s serial=%s uid=%s fw=%s vid=0x%04x pid=0x%04x\n", i, info->name(),
           info->serialNumber(), info->uid(), info->firmwareVersion(), info->vid(), info->pid());
  }

  ob::Pipeline pipe;
  auto dev = pipe.getDevice();
  printf("-- sensor list --\n");
  auto sensors = dev->getSensorList();
  for (uint32_t i = 0; i < sensors->count(); ++i) {
    printf("sensor[%u] type=%d\n", i, (int)sensors->type(i));
  }

  auto plist = pipe.getStreamProfileList(OB_SENSOR_COLOR);
  printf("-- color profiles (%u) --\n", plist->count());
  for (uint32_t i = 0; i < plist->count(); ++i) {
    auto p = plist->getProfile(i);
    if (p->is<ob::VideoStreamProfile>()) {
      auto vp = p->as<ob::VideoStreamProfile>();
      auto intr = vp->getIntrinsic();
      auto dist = vp->getDistortion();
      printf("color[%u] %ux%u@%ufps fmt=%s | fx=%.3f fy=%.3f cx=%.3f cy=%.3f "
             "| k1=%.6f k2=%.6f k3=%.6f k4=%.6f k5=%.6f k6=%.6f p1=%.6f p2=%.6f\n",
             i, vp->width(), vp->height(), vp->fps(), fmtName(vp->format()), intr.fx, intr.fy,
             intr.cx, intr.cy, dist.k1, dist.k2, dist.k3, dist.k4, dist.k5, dist.k6, dist.p1,
             dist.p2);
    } else {
      printf("color[%u] non-video type=%d\n", i, (int)p->type());
    }
  }

  try {
    auto cp = pipe.getCameraParam();
    printf("-- pipeline camera param --\n color fx=%.3f fy=%.3f cx=%.3f cy=%.3f %dx%d\n",
           cp.rgbIntrinsic.fx, cp.rgbIntrinsic.fy, cp.rgbIntrinsic.cx, cp.rgbIntrinsic.cy,
           cp.rgbIntrinsic.width, cp.rgbIntrinsic.height);
  } catch (ob::Error &e) {
    printf("getCameraParam failed: %s\n", e.getMessage());
  }
  return 0;
} catch (ob::Error &e) {
  fprintf(stderr, "ob error: name=%s args=%s msg=%s type=%d\n", e.getName(), e.getArgs(),
          e.getMessage(), (int)e.getExceptionType());
  return 1;
} catch (std::exception &e) {
  fprintf(stderr, "std error: %s\n", e.what());
  return 1;
}
