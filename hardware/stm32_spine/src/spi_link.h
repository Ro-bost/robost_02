/* SPI3 slave link to the Jetson:
 *
 *   PC10 SCK (CN7-1), PC11 MISO (CN7-2), PC12 MOSI (CN7-3), PA15 NSS (CN7-17)
 *   mode 0 (CPOL 0, CPHA 0), 8 bit, MSB first, hardware NSS
 *
 * Every transaction is SPINE_XFER_BYTES long; DMA1 stream 0 receives the command, stream 5
 * sends the reply prepared before. The rising NSS edge (EXTI15) ends a transaction; the main
 * loop then takes the command, and arms the next reply when it is due: SPI3 is reset (no
 * stale byte survives a short transaction) and both DMA streams are loaded again.
 */
#ifndef SPI_LINK_H
#define SPI_LINK_H

#include <stdint.h>

void spi_link_init(void);

/* The buffer the next reply is built in (SPINE_XFER_BYTES). Only while not armed. */
uint8_t* spi_link_tx_buffer(void);

/* Makes the reply in spi_link_tx_buffer() the answer to the next transaction. Call only
 * while NSS is high (between transactions). */
void spi_link_arm(void);

int spi_link_armed(void);
int spi_link_nss_high(void);

/* A transaction ended: returns how many bytes it carried and points *rx at them; -1 when
 * none ended (or its last byte may still be on its way to memory). Disarms the link. */
int spi_link_take(const uint8_t** rx);

/* Transactions the master started while no reply was armed (lost; it read garbage). */
uint32_t spi_link_unarmed(void);

#endif /* SPI_LINK_H */
