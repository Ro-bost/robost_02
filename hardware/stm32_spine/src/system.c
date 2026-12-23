/* CMSIS start-up hooks. SystemInit runs from the reset handler before .data and .bss are set
 * up, so it touches nothing but core registers; board_clock_init sets the clock later. */
#include "stm32f4xx.h"

uint32_t SystemCoreClock = 16000000u;  /* HSI until board_clock_init */

void SystemInit(void) {
  SCB->CPACR |= (3u << (10 * 2)) | (3u << (11 * 2));  /* FPU (CP10, CP11) full access */
  __DSB();
  __ISB();
}

void SystemCoreClockUpdate(void) {}
