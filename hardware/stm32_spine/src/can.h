/* The two bxCAN controllers at 1 Mbit/s:
 *
 *   bus 0 = CAN1: PB8 RX (CN10-3), PB9 TX (CN10-5)
 *   bus 1 = CAN2: PB12 RX (CN10-16), PB13 TX (CN10-30)
 *
 * Received frames go from the FIFO 0 interrupt into the spine_core receive rings; frames to
 * send leave the spine_core queues from the main loop (can_service), oldest first.
 */
#ifndef CAN_H
#define CAN_H

#include <stdint.h>

#include "spine_core.h"

/* Starts both controllers. Returns a bit per bus (bit 0: CAN1) that joined the bus; one
 * that did not yet (bus unpowered, no transceiver) joins by itself once the bus is idle. */
uint32_t can_init(spine_core_t* core);

/* Main loop: counts finished and failed frames, aborts frames pending longer than
 * CAN_TX_TIMEOUT_US (nobody acknowledges them), loads queued frames into free mailboxes. */
void can_service(uint32_t now_us);

/* Error counters and state per bus, for the reply. */
void can_status(spine_bus_status_t out[SPINE_BUSES]);

/* Frames given up per bus (aborted after the timeout), for the log. */
uint32_t can_aborted(int bus);

#define CAN_TX_TIMEOUT_US 2000u

#endif /* CAN_H */
