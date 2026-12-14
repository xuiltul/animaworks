import { existsSync } from 'node:fs'
import { chromium } from 'playwright'
export const launch = () => {
  const chrome = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
  return chromium.launch({ executablePath: existsSync(chrome) ? chrome : undefined })
}
