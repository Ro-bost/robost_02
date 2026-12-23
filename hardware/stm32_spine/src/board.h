/* Nucleo-F446RE board support: clock, pins, the 1 MHz clock, log UART, LED, board number,
 * independent watchdog. Register level (CMSIS headers only, no HAL).
 *
 *   PA5   LED (LD2)                     PC0   board number jumper (to GND: board 1)
 *   PA2   USART2 TX -> ST-LINK virtual COM port, 115200 8N1
 */
#ifndef BOARD_H
#define BOARD_H

#include <stdint.h>

#include "stm32f4xx.h"

#define BOARD_SYSCLK_HZ 180000000u
#define BOARD_APB1_HZ 45000000u  /* CAN, SPI3, USART2; APB1 timers run at 90 MHz */

typedef enum {
  CLOCK_HSE_BYPASS = 0,  /* 8 MHz from the ST-LINK (its crystal) */
  CLOCK_HSI = 1          /* internal 16 MHz RC: the ST-LINK clock was missing */
} board_clock_t;

/* 180 MHz system clock. Called first, before board_init. */
board_clock_t board_clock_init(void);

/* Peripheral clocks, LED, board number pin, the microsecond clock, the log UART. */
void board_init(void);

/* Microseconds since start (TIM2, 32 bit: wraps every 71 minutes). */
static inline uint32_t board_us(void) { return TIM2->CNT; }
void board_delay_us(uint32_t us);

uint8_t board_id(void);               /* 0: PC0 open, 1: PC0 jumpered to GND */
const char* board_reset_cause(void);  /* why the chip last reset */
void board_led(int on);

/* Independent watchdog, about 100 ms (LSI): a hung bridge resets, and the motors' own CAN
 * timeout stops them meanwhile. Frozen while a debugger halts the core. */
void board_watchdog_start(void);
static inline void board_watchdog_kick(void) { IWDG->KR = 0xAAAAu; }

/* One log line on the ST-LINK virtual COM port (main loop only; dropped when the buffer is
 * full, never blocks). */
void board_log(const char* fmt, ...) __attribute__((format(printf, 1, 2)));

/* Pin helpers. */
enum { PULL_NONE = 0u, PULL_UP = 1u, PULL_DOWN = 2u };

static inline void pin_af(GPIO_TypeDef* g, uint32_t pin, uint32_t af, uint32_t pull) {
  const uint32_t s2 = 2u * pin, s4 = 4u * (pin & 7u);
  g->AFR[pin >> 3] = (g->AFR[pin >> 3] & ~(0xFu << s4)) | (af << s4);
  g->OSPEEDR |= 3u << s2;
  g->OTYPER &= ~(1u << pin);
  g->PUPDR = (g->PUPDR & ~(3u << s2)) | (pull << s2);
  g->MODER = (g->MODER & ~(3u << s2)) | (2u << s2);
}

static inline void pin_input(GPIO_TypeDef* g, uint32_t pin, uint32_t pull) {
  const uint32_t s2 = 2u * pin;
  g->PUPDR = (g->PUPDR & ~(3u << s2)) | (pull << s2);
  g->MODER &= ~(3u << s2);
}

static inline void pin_output(GPIO_TypeDef* g, uint32_t pin) {
  const uint32_t s2 = 2u * pin;
  g->OTYPER &= ~(1u << pin);
  g->MODER = (g->MODER & ~(3u << s2)) | (1u << s2);
}

#endif /* BOARD_H */
