#include "spi_link.h"

#include "board.h"
#include "spine_protocol.h"

static uint8_t g_rx[SPINE_XFER_BYTES] __attribute__((aligned(4)));
static uint8_t g_tx[SPINE_XFER_BYTES] __attribute__((aligned(4)));
static volatile uint8_t g_armed;     /* a reply waits in the DMA for the next transaction */
static volatile uint8_t g_ended;     /* a transaction ended, not taken yet */
static volatile uint32_t g_end_us;   /* when */
static volatile uint32_t g_unarmed;  /* transactions while not armed */

void spi_link_init(void) {
  pin_af(GPIOC, 10, 6, PULL_DOWN);  /* SCK, idles low in mode 0 */
  pin_af(GPIOC, 11, 6, PULL_NONE);  /* MISO */
  pin_af(GPIOC, 12, 6, PULL_NONE);  /* MOSI */
  pin_af(GPIOA, 15, 6, PULL_UP);    /* NSS: high (idle) with the Jetson unplugged */

  /* EXTI15 <- PA15, rising edge: end of a transaction. The pin stays in its SPI function;
   * the EXTI sees its input all the same. */
  SYSCFG->EXTICR[3] = (SYSCFG->EXTICR[3] & ~SYSCFG_EXTICR4_EXTI15) | SYSCFG_EXTICR4_EXTI15_PA;
  EXTI->RTSR |= EXTI_RTSR_TR15;
  EXTI->FTSR &= ~EXTI_FTSR_TR15;
  EXTI->PR = EXTI_PR_PR15;
  EXTI->IMR |= EXTI_IMR_MR15;
  NVIC_SetPriority(EXTI15_10_IRQn, 0);
  NVIC_EnableIRQ(EXTI15_10_IRQn);
}

void EXTI15_10_IRQHandler(void) {
  if (EXTI->PR & EXTI_PR_PR15) {
    EXTI->PR = EXTI_PR_PR15;
    if (g_armed) {
      g_armed = 0;
      g_end_us = board_us();
      g_ended = 1;
    } else {
      ++g_unarmed;
    }
  }
}

uint8_t* spi_link_tx_buffer(void) { return g_tx; }
int spi_link_armed(void) { return g_armed; }
int spi_link_nss_high(void) { return (GPIOA->IDR & (1u << 15)) != 0; }
uint32_t spi_link_unarmed(void) { return g_unarmed; }

static void stop(void) {
  SPI3->CR1 = 0;
  DMA1_Stream0->CR = 0;
  DMA1_Stream5->CR = 0;
  while ((DMA1_Stream0->CR | DMA1_Stream5->CR) & DMA_SxCR_EN) {
  }
}

int spi_link_take(const uint8_t** rx) {
  if (!g_ended) return -1;
  /* NSS can rise a moment before the DMA has stored the last byte. */
  if (board_us() - g_end_us < 3u) return -1;
  g_ended = 0;
  const int got = SPINE_XFER_BYTES - (int)DMA1_Stream0->NDTR;
  stop();
  *rx = g_rx;
  return got;
}

void spi_link_arm(void) {
  stop();
  /* A reset clears whatever a short or garbled transaction left in the SPI (a half-sent
   * byte, the overrun flag). */
  RCC->APB1RSTR |= RCC_APB1RSTR_SPI3RST;
  RCC->APB1RSTR &= ~RCC_APB1RSTR_SPI3RST;

  DMA1->LIFCR = DMA_LIFCR_CFEIF0 | DMA_LIFCR_CDMEIF0 | DMA_LIFCR_CTEIF0 | DMA_LIFCR_CHTIF0 |
                DMA_LIFCR_CTCIF0;
  DMA1->HIFCR = DMA_HIFCR_CFEIF5 | DMA_HIFCR_CDMEIF5 | DMA_HIFCR_CTEIF5 | DMA_HIFCR_CHTIF5 |
                DMA_HIFCR_CTCIF5;
  /* stream 0, channel 0: SPI3 RX -> g_rx, bytes, very high priority */
  DMA1_Stream0->PAR = (uint32_t)&SPI3->DR;
  DMA1_Stream0->M0AR = (uint32_t)g_rx;
  DMA1_Stream0->NDTR = SPINE_XFER_BYTES;
  DMA1_Stream0->FCR = 0;
  DMA1_Stream0->CR = (0u << DMA_SxCR_CHSEL_Pos) | (3u << DMA_SxCR_PL_Pos) | DMA_SxCR_MINC;
  /* stream 5, channel 0: g_tx -> SPI3 TX, bytes, high priority */
  DMA1_Stream5->PAR = (uint32_t)&SPI3->DR;
  DMA1_Stream5->M0AR = (uint32_t)g_tx;
  DMA1_Stream5->NDTR = SPINE_XFER_BYTES;
  DMA1_Stream5->FCR = 0;
  DMA1_Stream5->CR =
      (0u << DMA_SxCR_CHSEL_Pos) | (2u << DMA_SxCR_PL_Pos) | DMA_SxCR_MINC | DMA_SxCR_DIR_0;
  __DSB();  /* the reply is in memory before the DMA reads it */

  SPI3->CR2 = SPI_CR2_RXDMAEN;
  DMA1_Stream0->CR |= DMA_SxCR_EN;
  DMA1_Stream5->CR |= DMA_SxCR_EN;
  SPI3->CR2 = SPI_CR2_RXDMAEN | SPI_CR2_TXDMAEN;
  g_ended = 0;
  g_armed = 1;
  /* slave, mode 0, 8 bit, MSB first, hardware NSS; the TX DMA preloads the first byte */
  SPI3->CR1 = SPI_CR1_SPE;
}
