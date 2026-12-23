#include "spine_link.hpp"

#include <fcntl.h>
#include <linux/spi/spidev.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <system_error>

namespace robot {
namespace {

class Spidev : public Bridge {
 public:
  Spidev(const std::string& device, uint32_t hz) : device_(device), hz_(hz) {
    fd_ = open(device.c_str(), O_RDWR | O_CLOEXEC);
    if (fd_ < 0) Fail("open " + device);
    uint8_t mode = SPI_MODE_0, bits = 8;
    if (ioctl(fd_, SPI_IOC_WR_MODE, &mode) < 0) Fail(device + ": SPI mode");
    if (ioctl(fd_, SPI_IOC_WR_BITS_PER_WORD, &bits) < 0) Fail(device + ": bits per word");
    if (ioctl(fd_, SPI_IOC_WR_MAX_SPEED_HZ, &hz_) < 0) Fail(device + ": speed");
  }
  ~Spidev() override {
    if (fd_ >= 0) close(fd_);
  }

  void Transfer(const uint8_t* tx, uint8_t* rx) override {
    spi_ioc_transfer t{};
    t.tx_buf = reinterpret_cast<uintptr_t>(tx);
    t.rx_buf = reinterpret_cast<uintptr_t>(rx);
    t.len = SPINE_XFER_BYTES;
    t.speed_hz = hz_;
    t.bits_per_word = 8;
    if (ioctl(fd_, SPI_IOC_MESSAGE(1), &t) < 0) Fail(device_ + ": transfer");
  }
  std::string Name() const override { return device_; }

 private:
  [[noreturn]] void Fail(const std::string& what) {
    const int e = errno;
    if (fd_ >= 0) close(fd_);
    fd_ = -1;
    throw std::system_error(e, std::generic_category(), what);
  }
  std::string device_;
  uint32_t hz_;
  int fd_ = -1;
};

}  // namespace

std::unique_ptr<Bridge> OpenSpidev(const std::string& device, uint32_t hz) {
  return std::make_unique<Spidev>(device, hz);
}

spine_frame_t ToSpine(const can_frame& f) {
  spine_frame_t s{};
  if (f.can_id & CAN_EFF_FLAG)
    s.id = (f.can_id & CAN_EFF_MASK) | SPINE_ID_EXT;
  else
    s.id = f.can_id & CAN_SFF_MASK;
  if (f.can_id & CAN_RTR_FLAG) s.id |= SPINE_ID_RTR;
  s.dlc = f.can_dlc > 8 ? 8 : f.can_dlc;
  std::memcpy(s.data, f.data, 8);
  return s;
}

can_frame FromSpine(const spine_frame_t& s) {
  can_frame f{};
  if (s.id & SPINE_ID_EXT)
    f.can_id = (s.id & SPINE_ID_MASK) | CAN_EFF_FLAG;
  else
    f.can_id = s.id & CAN_SFF_MASK;
  if (s.id & SPINE_ID_RTR) f.can_id |= CAN_RTR_FLAG;
  f.can_dlc = s.dlc > 8 ? 8 : s.dlc;
  std::memcpy(f.data, s.data, 8);
  return f;
}

SpineBoard::SpineBoard(std::unique_ptr<Bridge> bridge, int board)
    : bridge_(std::move(bridge)), board_(board) {}

bool SpineBoard::Exchange(uint8_t type, const FrameSet& out, const uint8_t expect[SPINE_BUSES],
                          uint16_t deadline_us) {
  spine_command_t c{};
  c.magic = SPINE_CMD_MAGIC;
  c.version = SPINE_PROTOCOL_VERSION;
  c.type = type;
  const uint32_t prev = seq_;
  c.seq = ++seq_;
  for (int b = 0; b < SPINE_BUSES; ++b) {
    c.count[b] = out.n[b];
    c.expect[b] = expect[b];
    std::memcpy(c.frames[b], out.f[b], sizeof(spine_frame_t) * out.n[b]);
  }
  c.reply_deadline_us = deadline_us;
  spine_seal_command(&c);
  std::memset(tx_, 0, sizeof tx_);
  std::memcpy(tx_, &c, sizeof c);
  bridge_->Transfer(tx_, rx_);
  ++transfers;

  spine_reply_t r;
  std::memcpy(&r, rx_, sizeof r);
  const bool valid = spine_reply_valid(&r) != 0;
  if (valid) seen_board = r.board;
  if (!valid || r.board != board_) {
    ++bad_replies;
    ++bad_run;
    in_order_ = false;
    return false;
  }
  bad_run = 0;
  reply_ = r;
  in_order_ = r.seq == prev;
  if (!in_order_) ++out_of_order;
  if (r.flags & SPINE_FLAG_BOOT) ++boots;
  return true;
}

std::string SpineBoard::Stats() const {
  const spine_reply_t& r = reply_;
  char buf[256];
  std::snprintf(buf, sizeof buf,
                "board %d (%s): %ld transfers, %ld bad, %ld out of order, %ld boots | bridge: "
                "spi errors %u, tx drops %u/%u, rx drops %u/%u, tec %u/%u, rec %u/%u",
                board_, bridge_->Name().c_str(), transfers, bad_replies, out_of_order, boots,
                r.spi_errors, r.tx_drops[0], r.tx_drops[1], r.rx_drops[0], r.rx_drops[1],
                r.tec[0], r.tec[1], r.rec[0], r.rec[1]);
  return buf;
}

}  // namespace robot
