#include "robstride.hpp"

#include <linux/can/error.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <poll.h>  // ppoll (_GNU_SOURCE, set by g++)
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <ctime>
#include <stdexcept>
#include <system_error>

namespace robstride {
namespace {

void PutU16Be(uint8_t* p, uint16_t v) {
  p[0] = uint8_t(v >> 8);
  p[1] = uint8_t(v);
}
uint16_t GetU16Be(const uint8_t* p) { return uint16_t(p[0] << 8 | p[1]); }

// int(x) then np.clip(.., 0, 0xFFFF), as the SDK does (int() truncates toward zero).
uint16_t ToU16(double x) {
  if (!(x > 0.0)) return 0;  // also NaN
  if (x >= 65535.0) return 0xFFFF;
  return uint16_t(x);
}

can_frame Frame(uint8_t type, uint16_t extra, uint8_t device) {
  can_frame f{};
  f.can_id = MakeId(type, extra, device) | CAN_EFF_FLAG;
  f.can_dlc = 8;
  return f;
}

[[noreturn]] void Fail(const char* what) {
  throw std::system_error(errno, std::generic_category(), what);
}

}  // namespace

Range ModelRange(const std::string& model) {
  const double p = 4.0 * M_PI;
  if (model == "rs-00") return {p, 50, 17, 500, 5};
  if (model == "rs-01") return {p, 44, 17, 500, 5};
  if (model == "rs-02") return {p, 44, 17, 500, 5};
  if (model == "rs-03") return {p, 50, 60, 5000, 100};
  if (model == "rs-04") return {p, 15, 120, 5000, 100};
  if (model == "rs-05") return {p, 33, 17, 500, 5};
  if (model == "rs-06") return {p, 50, 36, 5000, 100};  // manual, not the SDK's 20 / 60
  throw std::invalid_argument("unknown RobStride model: " + model);
}

can_frame EncodeMit(uint8_t device, const MitCommand& c, const Range& r) {
  const double pos = std::clamp(c.pos, -r.pos, r.pos);
  const double vel = std::clamp(c.vel, -r.vel, r.vel);
  const double kp = std::clamp(c.kp, 0.0, r.kp);
  const double kd = std::clamp(c.kd, 0.0, r.kd);
  // The SDK does not clip the torque before scaling, only the u16.
  const uint16_t torque = ToU16((c.torque / r.torque + 1.0) * 0x7FFF);
  can_frame f = Frame(type::kOperationControl, torque, device);
  PutU16Be(f.data + 0, ToU16((pos / r.pos + 1.0) * 0x7FFF));
  PutU16Be(f.data + 2, ToU16((vel / r.vel + 1.0) * 0x7FFF));
  PutU16Be(f.data + 4, ToU16(kp / r.kp * 0xFFFF));
  PutU16Be(f.data + 6, ToU16(kd / r.kd * 0xFFFF));
  return f;
}

can_frame EncodeEnable(uint8_t device) { return Frame(type::kEnable, kHostId, device); }
can_frame EncodeDisable(uint8_t device) { return Frame(type::kDisable, kHostId, device); }

can_frame EncodeRead(uint8_t device, uint16_t index) {
  can_frame f = Frame(type::kReadParameter, kHostId, device);
  f.data[0] = uint8_t(index);
  f.data[1] = uint8_t(index >> 8);
  return f;
}

// Parameter write: index (u16 LE), 0 (u16), value (4 bytes LE).
can_frame EncodeWriteInt8(uint8_t device, uint16_t index, int8_t value) {
  can_frame f = Frame(type::kWriteParameter, kHostId, device);
  f.data[0] = uint8_t(index);
  f.data[1] = uint8_t(index >> 8);
  f.data[4] = uint8_t(value);
  return f;
}

can_frame EncodeWriteUint32(uint8_t device, uint16_t index, uint32_t value) {
  can_frame f = Frame(type::kWriteParameter, kHostId, device);
  f.data[0] = uint8_t(index);
  f.data[1] = uint8_t(index >> 8);
  for (int i = 0; i < 4; ++i) f.data[4 + i] = uint8_t(value >> (8 * i));
  return f;
}

Reply Decode(const can_frame& f, uint8_t* device, Status* status, const Range* range) {
  if (!(f.can_id & CAN_EFF_FLAG) || (f.can_id & (CAN_RTR_FLAG | CAN_ERR_FLAG))) {
    return Reply::kOther;  // type-0 frames of a reconnecting motor come as standard ids
  }
  const uint32_t id = f.can_id & CAN_EFF_MASK;
  const uint8_t kind = (id >> 24) & 0x1F;
  const uint16_t extra = (id >> 8) & 0xFFFF;
  if (kind == type::kFaultReport) {
    *device = extra & 0xFF;
    return Reply::kFault;
  }
  if (kind != type::kOperationStatus || f.can_dlc < 8) return Reply::kOther;
  *device = extra & 0xFF;
  if (status && range) {
    status->pos = (GetU16Be(f.data + 0) / double(0x7FFF) - 1.0) * range->pos;
    status->vel = (GetU16Be(f.data + 2) / double(0x7FFF) - 1.0) * range->vel;
    status->torque = (GetU16Be(f.data + 4) / double(0x7FFF) - 1.0) * range->torque;
    status->temp = GetU16Be(f.data + 6) * 0.1;
    status->flags = (extra >> 8) & 0x3F;
  }
  return Reply::kStatus;
}

Bus::Bus(const std::string& channel) {
  fd_ = socket(PF_CAN, SOCK_RAW, CAN_RAW);
  if (fd_ < 0) Fail("socket(PF_CAN)");
  ifreq ifr{};
  std::strncpy(ifr.ifr_name, channel.c_str(), IFNAMSIZ - 1);
  if (ioctl(fd_, SIOCGIFINDEX, &ifr) < 0) {
    const int e = errno;
    close(fd_);
    errno = e;
    Fail(("no CAN interface " + channel).c_str());
  }
  can_err_mask_t err_mask = CAN_ERR_MASK;  // receive error frames too, to count them
  setsockopt(fd_, SOL_CAN_RAW, CAN_RAW_ERR_FILTER, &err_mask, sizeof(err_mask));
  int on = 1;
  setsockopt(fd_, SOL_SOCKET, SO_TIMESTAMPNS, &on, sizeof(on));
  sockaddr_can addr{};
  addr.can_family = AF_CAN;
  addr.can_ifindex = ifr.ifr_ifindex;
  if (bind(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    const int e = errno;
    close(fd_);
    errno = e;
    Fail(("bind " + channel).c_str());
  }
}

Bus::~Bus() {
  if (fd_ >= 0) close(fd_);
}

bool Bus::Send(const can_frame& frame) {
  const ssize_t n = send(fd_, &frame, sizeof(frame), MSG_DONTWAIT);
  if (n == sizeof(frame)) return true;
  if (n < 0 && (errno == ENOBUFS || errno == EAGAIN)) return false;
  Fail("CAN send");
}

bool Bus::Receive(can_frame* frame, long timeout_us, int64_t* stamp_ns) {
  for (;;) {
    if (timeout_us > 0) {
      pollfd p{fd_, POLLIN, 0};
      const timespec ts{time_t(timeout_us / 1000000), long(timeout_us % 1000000) * 1000};
      const int r = ppoll(&p, 1, &ts, nullptr);  // poll() would round up to whole ms
      if (r < 0 && errno == EINTR) return false;
      if (r < 0) Fail("poll");
      if (r == 0) return false;
    }
    iovec iov{frame, sizeof(*frame)};
    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(timespec))];
    msghdr msg{};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = control;
    msg.msg_controllen = sizeof(control);
    const ssize_t n = recvmsg(fd_, &msg, MSG_DONTWAIT);
    if (n < 0) {
      if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) return false;
      Fail("CAN recv");
    }
    if (n != sizeof(*frame)) continue;
    if (frame->can_id & CAN_ERR_FLAG) {
      ++error_frames_;
      continue;  // count it, then look for a data frame
    }
    if (stamp_ns) {
      *stamp_ns = 0;
      for (cmsghdr* c = CMSG_FIRSTHDR(&msg); c; c = CMSG_NXTHDR(&msg, c)) {
        if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SO_TIMESTAMPNS) {
          timespec ts;
          std::memcpy(&ts, CMSG_DATA(c), sizeof(ts));
          *stamp_ns = int64_t(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
        }
      }
    }
    return true;
  }
}

namespace {
// Setup / shutdown frames must get out: wait for room in a full queue (until deadline).
bool SendBlocking(Bus& bus, const can_frame& frame, int64_t deadline) {
  while (!bus.Send(frame)) {
    if (RealtimeNs() > deadline) return false;
    const timespec pause{0, 200000};  // 0.2 ms
    nanosleep(&pause, nullptr);
  }
  return true;
}
}  // namespace

bool Request(Bus& bus, const can_frame& frame, uint8_t device, long timeout_us) {
  const int64_t deadline = RealtimeNs() + int64_t(timeout_us) * 1000;
  if (!SendBlocking(bus, frame, deadline)) return false;
  can_frame reply;
  for (;;) {
    const long left = long((deadline - RealtimeNs()) / 1000);
    if (left <= 0 || !bus.Receive(&reply, left)) return false;
    uint8_t from = 0;
    const Reply kind = Peek(reply, &from);
    if (from != device) continue;
    if (kind == Reply::kFault) return false;
    if (kind == Reply::kStatus) return true;
  }
}

bool ReadParameter(Bus& bus, uint8_t device, uint16_t index, uint8_t value[4], long timeout_us) {
  const int64_t deadline = RealtimeNs() + int64_t(timeout_us) * 1000;
  if (!SendBlocking(bus, EncodeRead(device, index), deadline)) return false;
  can_frame reply;
  for (;;) {
    const long left = long((deadline - RealtimeNs()) / 1000);
    if (left <= 0 || !bus.Receive(&reply, left)) return false;
    if (!(reply.can_id & CAN_EFF_FLAG)) continue;
    const uint32_t id = reply.can_id & CAN_EFF_MASK;
    const uint8_t kind = (id >> 24) & 0x1F, from = (id >> 8) & 0xFF;
    const uint16_t got = uint16_t(reply.data[0] | reply.data[1] << 8);
    if (kind != type::kReadParameter || from != device || got != index) continue;
    std::memcpy(value, reply.data + 4, 4);
    return true;
  }
}

int64_t RealtimeNs() {
  timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  return int64_t(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

}  // namespace robstride
