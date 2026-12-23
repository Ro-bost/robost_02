#include "board.h"

#include <stdarg.h>
#include <stdio.h>

/* ---- clock ------------------------------------------------------------------------------ */

static int wait_set(volatile uint32_t* reg, uint32_t mask, uint32_t spins) {
  while (!(*reg & mask))
    if (spins-- == 0) return 0;
  return 1;
}

board_clock_t board_clock_init(void) {
  RCC->APB1ENR |= RCC_APB1ENR_PWREN;
  (void)RCC->APB1ENR;
  PWR->CR |= PWR_CR_VOS;  /* regulator scale 1 (applies once the PLL runs) */

  /* The ST-LINK feeds its 8 MHz crystal clock (MCO) to PH0: HSE in bypass mode. Without it
   * (board variant, solder bridges changed) run from the internal RC oscillator. */
  board_clock_t source = CLOCK_HSE_BYPASS;
  RCC->CR |= RCC_CR_HSEBYP;
  RCC->CR |= RCC_CR_HSEON;
  if (!wait_set(&RCC->CR, RCC_CR_HSERDY, 50000u)) {  /* ~15 ms on the 16 MHz HSI */
    RCC->CR &= ~RCC_CR_HSEON;
    while (RCC->CR & RCC_CR_HSERDY) {
    }
    RCC->CR &= ~RCC_CR_HSEBYP;
    source = CLOCK_HSI;
  }

  /* PLL: 2 MHz in, VCO 360 MHz, SYSCLK = VCO / 2 = 180 MHz (Q, R unused but in range). */
  const uint32_t m = source == CLOCK_HSE_BYPASS ? 4u : 8u;
  RCC->PLLCFGR = (m << RCC_PLLCFGR_PLLM_Pos) | (180u << RCC_PLLCFGR_PLLN_Pos) |
                 (0u << RCC_PLLCFGR_PLLP_Pos) | (7u << RCC_PLLCFGR_PLLQ_Pos) |
                 (2u << RCC_PLLCFGR_PLLR_Pos) |
                 (source == CLOCK_HSE_BYPASS ? RCC_PLLCFGR_PLLSRC_HSE : 0u);
  RCC->CR |= RCC_CR_PLLON;
  while (!(RCC->CR & RCC_CR_PLLRDY)) {
  }

  /* Over-drive, needed above 168 MHz. */
  PWR->CR |= PWR_CR_ODEN;
  while (!(PWR->CSR & PWR_CSR_ODRDY)) {
  }
  PWR->CR |= PWR_CR_ODSWEN;
  while (!(PWR->CSR & PWR_CSR_ODSWRDY)) {
  }

  FLASH->ACR = FLASH_ACR_LATENCY_5WS | FLASH_ACR_PRFTEN | FLASH_ACR_ICEN | FLASH_ACR_DCEN;
  while ((FLASH->ACR & FLASH_ACR_LATENCY) != FLASH_ACR_LATENCY_5WS) {
  }
  /* AHB 180 MHz, APB1 45 MHz (its timers 90 MHz), APB2 90 MHz; then switch. */
  RCC->CFGR = RCC_CFGR_HPRE_DIV1 | RCC_CFGR_PPRE1_DIV4 | RCC_CFGR_PPRE2_DIV2;
  RCC->CFGR |= RCC_CFGR_SW_PLL;
  while ((RCC->CFGR & RCC_CFGR_SWS) != RCC_CFGR_SWS_PLL) {
  }
  /* If the ST-LINK clock stops later (USB replugged, ST-LINK reset), the clock security
   * system raises an NMI and the handler below restarts the bridge. */
  if (source == CLOCK_HSE_BYPASS) RCC->CR |= RCC_CR_CSSON;
  SystemCoreClock = BOARD_SYSCLK_HZ;
  return source;
}

void NMI_Handler(void) {
  if (RCC->CIR & RCC_CIR_CSSF) {
    RCC->CIR |= RCC_CIR_CSSC;
    NVIC_SystemReset();
  }
  for (;;) {
  }  /* anything else: the independent watchdog resets the chip */
}

void HardFault_Handler(void) {
  GPIOA->BSRR = 1u << 5;  /* LED on, then the watchdog resets */
  for (;;) {
  }
}

/* ---- reset cause, pins, timer ----------------------------------------------------------- */

static const char* g_reset_cause = "unknown";

static void read_reset_cause(void) {
  const uint32_t csr = RCC->CSR;
  if (csr & RCC_CSR_IWDGRSTF)
    g_reset_cause = "WATCHDOG (bridge hung)";
  else if (csr & RCC_CSR_WWDGRSTF)
    g_reset_cause = "window watchdog";
  else if (csr & RCC_CSR_SFTRSTF)
    g_reset_cause = "software (flash, debugger or lost ST-LINK clock)";
  else if (csr & RCC_CSR_LPWRRSTF)
    g_reset_cause = "low power";
  else if (csr & RCC_CSR_PORRSTF)
    g_reset_cause = "power on";
  else if (csr & RCC_CSR_BORRSTF)
    g_reset_cause = "brown-out (supply dipped)";
  else if (csr & RCC_CSR_PINRSTF)
    g_reset_cause = "reset button / pin";
  RCC->CSR |= RCC_CSR_RMVF;
}

const char* board_reset_cause(void) { return g_reset_cause; }

void board_init(void) {
  read_reset_cause();
  RCC->AHB1ENR |= RCC_AHB1ENR_GPIOAEN | RCC_AHB1ENR_GPIOBEN | RCC_AHB1ENR_GPIOCEN |
                  RCC_AHB1ENR_DMA1EN;
  RCC->APB1ENR |= RCC_APB1ENR_TIM2EN | RCC_APB1ENR_USART2EN | RCC_APB1ENR_CAN1EN |
                  RCC_APB1ENR_CAN2EN | RCC_APB1ENR_SPI3EN;
  RCC->APB2ENR |= RCC_APB2ENR_SYSCFGEN;
  (void)RCC->APB2ENR;
  __DSB();

  pin_output(GPIOA, 5);           /* LED */
  pin_input(GPIOC, 0, PULL_UP);   /* board number jumper */
  pin_af(GPIOA, 2, 7, PULL_NONE); /* USART2 TX */
  pin_af(GPIOA, 3, 7, PULL_UP);   /* USART2 RX (unused) */

  /* TIM2: free-running 32-bit microsecond counter (90 MHz / 90). */
  TIM2->PSC = 89u;
  TIM2->ARR = 0xFFFFFFFFu;
  TIM2->EGR = TIM_EGR_UG;
  TIM2->CR1 = TIM_CR1_CEN;

  /* USART2 115200 8N1, transmit only (interrupt driven, see board_log). */
  USART2->BRR = (BOARD_APB1_HZ + 115200u / 2u) / 115200u;
  USART2->CR1 = USART_CR1_UE | USART_CR1_TE;
  NVIC_SetPriority(USART2_IRQn, 3);
  NVIC_EnableIRQ(USART2_IRQn);

  DBGMCU->APB1FZ |= DBGMCU_APB1_FZ_DBG_IWDG_STOP;
}

void board_delay_us(uint32_t us) {
  const uint32_t t0 = board_us();
  while (board_us() - t0 < us) {
  }
}

uint8_t board_id(void) {
  board_delay_us(1000);  /* let the pull-up settle */
  return (GPIOC->IDR & 1u) ? (uint8_t)0 : (uint8_t)1;
}

void board_led(int on) { GPIOA->BSRR = on ? (1u << 5) : (1u << (5 + 16)); }

void board_watchdog_start(void) {
  IWDG->KR = 0xCCCCu;  /* start (LSI on) */
  IWDG->KR = 0x5555u;  /* unlock PR, RLR */
  IWDG->PR = 0u;       /* LSI / 4: ~8 kHz */
  IWDG->RLR = 800u;    /* ~100 ms (LSI varies 17..47 kHz: 70..190 ms) */
  while (IWDG->SR & (IWDG_SR_PVU | IWDG_SR_RVU)) {
  }
  IWDG->KR = 0xAAAAu;
}

/* ---- log UART --------------------------------------------------------------------------- */

#define LOG_BUF 2048u  /* power of two */
static char g_log[LOG_BUF];
static volatile uint32_t g_log_head;  /* main loop writes */
static volatile uint32_t g_log_tail;  /* interrupt reads */

static void log_put(char c) {
  const uint32_t head = g_log_head;
  if (head - g_log_tail >= LOG_BUF) return;  /* full: drop */
  g_log[head % LOG_BUF] = c;
  __atomic_signal_fence(__ATOMIC_RELEASE);
  g_log_head = head + 1u;
}

void board_log(const char* fmt, ...) {
  char line[200];
  va_list ap;
  va_start(ap, fmt);
  int n = vsnprintf(line, sizeof line, fmt, ap);
  va_end(ap);
  if (n < 0) return;
  if (n > (int)sizeof line - 1) n = (int)sizeof line - 1;
  for (int i = 0; i < n; ++i) log_put(line[i]);
  log_put('\r');
  log_put('\n');
  USART2->CR1 |= USART_CR1_TXEIE;
}

void USART2_IRQHandler(void) {
  if ((USART2->SR & USART_SR_TXE) && (USART2->CR1 & USART_CR1_TXEIE)) {
    const uint32_t tail = g_log_tail;
    if (tail != g_log_head) {
      __atomic_signal_fence(__ATOMIC_ACQUIRE);
      USART2->DR = (uint8_t)g_log[tail % LOG_BUF];
      g_log_tail = tail + 1u;
    } else {
      USART2->CR1 &= ~USART_CR1_TXEIE;
    }
  }
}
