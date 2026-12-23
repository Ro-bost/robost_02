#include "can.h"

#include <string.h>

#include "board.h"

/* 1 Mbit/s from APB1 45 MHz: prescaler 3 -> 15 MHz time quanta, 1 + 11 + 3 = 15 quanta per
 * bit, sample point 80 %. SJW 3 (= phase segment 2) for the widest clock tolerance. */
#define CAN_BRP 3u
#define CAN_BS1 11u
#define CAN_BS2 3u
#define CAN_SJW 3u

static CAN_TypeDef* const kCan[SPINE_BUSES] = {CAN1, CAN2};
static spine_core_t* g_core;
static uint32_t g_loaded_us[SPINE_BUSES][3];  /* when each mailbox was loaded */
static uint8_t g_aborting[SPINE_BUSES];       /* mailboxes with an abort requested (bits) */
static uint32_t g_aborted[SPINE_BUSES];

static uint32_t start(CAN_TypeDef* can) {
  can->MCR = CAN_MCR_INRQ;  /* out of sleep, into initialization */
  const uint32_t t0 = board_us();
  while ((can->MSR & (CAN_MSR_INAK | CAN_MSR_SLAK)) != CAN_MSR_INAK)
    if (board_us() - t0 > 10000u) return 0;
  /* automatic bus-off recovery, mailboxes leave in request order, keep running while a
   * debugger halts the core, automatic retransmission on */
  can->MCR = CAN_MCR_INRQ | CAN_MCR_ABOM | CAN_MCR_TXFP;
  can->BTR = ((CAN_SJW - 1u) << CAN_BTR_SJW_Pos) | ((CAN_BS2 - 1u) << CAN_BTR_TS2_Pos) |
             ((CAN_BS1 - 1u) << CAN_BTR_TS1_Pos) | ((CAN_BRP - 1u) << CAN_BTR_BRP_Pos);
  can->IER = CAN_IER_FMPIE0;
  can->MCR &= ~CAN_MCR_INRQ;
  /* Leaving initialization needs 11 recessive bits on RX (an idle, powered bus). */
  const uint32_t t1 = board_us();
  while (can->MSR & CAN_MSR_INAK)
    if (board_us() - t1 > 20000u) return 0;
  return 1;
}

/* CAN1 owns the 28 filter banks: 0..13 for CAN1, 14..27 for CAN2. One bank per controller
 * passes every frame (32-bit mask, all bits don't-care) into FIFO 0: the Jetson decodes. */
static void accept_all(void) {
  const uint32_t banks = (1u << 0) | (1u << 14);
  CAN1->FMR |= CAN_FMR_FINIT;
  CAN1->FMR = (CAN1->FMR & ~CAN_FMR_CAN2SB) | (14u << CAN_FMR_CAN2SB_Pos) | CAN_FMR_FINIT;
  CAN1->FA1R &= ~banks;
  CAN1->FM1R &= ~banks;   /* mask mode */
  CAN1->FS1R |= banks;    /* 32 bit */
  CAN1->FFA1R &= ~banks;  /* FIFO 0 */
  CAN1->sFilterRegister[0].FR1 = 0u;
  CAN1->sFilterRegister[0].FR2 = 0u;
  CAN1->sFilterRegister[14].FR1 = 0u;
  CAN1->sFilterRegister[14].FR2 = 0u;
  CAN1->FA1R |= banks;
  CAN1->FMR &= ~CAN_FMR_FINIT;
}

uint32_t can_init(spine_core_t* core) {
  g_core = core;
  pin_af(GPIOB, 8, 9, PULL_UP);    /* CAN1 RX (pulled up: recessive without a transceiver) */
  pin_af(GPIOB, 9, 9, PULL_NONE);  /* CAN1 TX */
  pin_af(GPIOB, 12, 9, PULL_UP);   /* CAN2 RX */
  pin_af(GPIOB, 13, 9, PULL_NONE); /* CAN2 TX */
  accept_all();
  uint32_t joined = 0;
  for (int b = 0; b < SPINE_BUSES; ++b)
    if (start(kCan[b])) joined |= 1u << b;
  NVIC_SetPriority(CAN1_RX0_IRQn, 1);
  NVIC_SetPriority(CAN2_RX0_IRQn, 1);
  NVIC_EnableIRQ(CAN1_RX0_IRQn);
  NVIC_EnableIRQ(CAN2_RX0_IRQn);
  return joined;
}

static void receive(int bus) {
  CAN_TypeDef* can = kCan[bus];
  while (can->RF0R & CAN_RF0R_FMP0) {
    const CAN_FIFOMailBox_TypeDef* mb = &can->sFIFOMailBox[0];
    const uint32_t rir = mb->RIR;
    spine_frame_t f;
    if (rir & CAN_RI0R_IDE)
      f.id = ((rir >> CAN_RI0R_EXID_Pos) & SPINE_ID_MASK) | SPINE_ID_EXT;
    else
      f.id = (rir >> CAN_RI0R_STID_Pos) & 0x7FFu;
    if (rir & CAN_RI0R_RTR) f.id |= SPINE_ID_RTR;
    const uint32_t dlc = mb->RDTR & CAN_RDT0R_DLC;
    f.dlc = (uint8_t)(dlc > 8u ? 8u : dlc);
    f.flags = 0;
    f.stamp = (uint16_t)board_us();
    const uint32_t lo = mb->RDLR, hi = mb->RDHR;
    memcpy(f.data, &lo, 4);
    memcpy(f.data + 4, &hi, 4);
    can->RF0R = CAN_RF0R_RFOM0;  /* release the FIFO slot; FMP0 counts down once done */
    while (can->RF0R & CAN_RF0R_RFOM0) {
    }
    spine_can_received(g_core, bus, &f);
  }
  if (can->RF0R & CAN_RF0R_FOVR0) {  /* the 3-frame FIFO overflowed (should never happen) */
    can->RF0R = CAN_RF0R_FOVR0;
    ++g_core->rx[bus].overflows;
  }
}

void CAN1_RX0_IRQHandler(void) { receive(0); }
void CAN2_RX0_IRQHandler(void) { receive(1); }

void can_service(uint32_t now_us) {
  for (int b = 0; b < SPINE_BUSES; ++b) {
    CAN_TypeDef* can = kCan[b];
    const uint32_t tsr = can->TSR;
    for (uint32_t m = 0; m < 3u; ++m) {
      const uint32_t done = CAN_TSR_RQCP0 << (8u * m), ok = CAN_TSR_TXOK0 << (8u * m);
      const uint32_t empty = CAN_TSR_TME0 << m, bit = 1u << m;
      if (tsr & done) {
        /* sent, or aborted / lost: writing RQCP clears the mailbox's status bits */
        if (!(tsr & ok)) {
          spine_tx_failed(g_core, b);
          if (g_aborting[b] & bit) ++g_aborted[b];
        }
        can->TSR = done;
        g_aborting[b] = (uint8_t)(g_aborting[b] & ~bit);
      } else if (!(tsr & empty) && !(g_aborting[b] & bit) &&
                 now_us - g_loaded_us[b][m] > CAN_TX_TIMEOUT_US) {
        /* still pending: nobody acknowledges (motors off, bus unplugged). Give it up so the
         * mailbox takes the next command. */
        can->TSR = CAN_TSR_ABRQ0 << (8u * m);
        g_aborting[b] = (uint8_t)(g_aborting[b] | bit);
      }
    }
    spine_frame_t f;
    while ((can->TSR & CAN_TSR_TME) && spine_tx_next(g_core, b, &f)) {
      const uint32_t m = (can->TSR & CAN_TSR_CODE) >> CAN_TSR_CODE_Pos;
      CAN_TxMailBox_TypeDef* mb = &can->sTxMailBox[m];
      uint32_t tir = (f.id & SPINE_ID_EXT)
                         ? (((f.id & SPINE_ID_MASK) << CAN_TI0R_EXID_Pos) | CAN_TI0R_IDE)
                         : ((f.id & 0x7FFu) << CAN_TI0R_STID_Pos);
      if (f.id & SPINE_ID_RTR) tir |= CAN_TI0R_RTR;
      uint32_t lo, hi;
      memcpy(&lo, f.data, 4);
      memcpy(&hi, f.data + 4, 4);
      mb->TDTR = (uint32_t)f.dlc & CAN_TDT0R_DLC;
      mb->TDLR = lo;
      mb->TDHR = hi;
      mb->TIR = tir | CAN_TI0R_TXRQ;
      g_loaded_us[b][m] = now_us;
    }
  }
}

void can_status(spine_bus_status_t out[SPINE_BUSES]) {
  for (int b = 0; b < SPINE_BUSES; ++b) {
    const uint32_t esr = kCan[b]->ESR;
    out[b].tec = (uint8_t)(esr >> CAN_ESR_TEC_Pos);
    out[b].rec = (uint8_t)(esr >> CAN_ESR_REC_Pos);
    out[b].flags = (uint8_t)(((esr & CAN_ESR_BOFF) ? SPINE_BUS_OFF : 0u) |
                             ((esr & CAN_ESR_EPVF) ? SPINE_BUS_PASSIVE : 0u) |
                             ((esr & CAN_ESR_EWGF) ? SPINE_BUS_WARNING : 0u));
  }
}

uint32_t can_aborted(int bus) { return g_aborted[bus]; }
