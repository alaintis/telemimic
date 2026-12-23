import assert from "node:assert/strict";
import { test } from "node:test";
import { chromium } from "playwright";

// This also exercises the deployed Pages URL, including WASM and worker paths below /telemimic/.
test("the browser policy walks the free-standing G1 and resets its state", { timeout: 180_000 }, async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE || undefined,
    args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
  });
  try {
    const page = await browser.newPage();
    const errors = [];
    let meshAttempts = 0;
    await page.context().route("**/robot/pelvis.STL", (route) => {
      meshAttempts++;
      return meshAttempts === 1 ? route.abort("connectionreset") : route.continue();
    });
    page.on("pageerror", (error) => errors.push(error.message));
    await page.goto(process.env.TELEMIMIC_URL || "http://127.0.0.1:4173/");
    await page.getByRole("button", { name: "Start simulator" }).click();
    await page.waitForFunction(
      () => document.querySelector("#status").textContent === "Live simulation",
      null,
      { timeout: 120_000 },
    );
    await page.waitForFunction(() => parseFloat(document.querySelector("#clock").textContent) >= 0.4);
    const initial = parseFloat(await page.locator("#distance").textContent());
    await page.keyboard.down("w");
    await page.waitForFunction(
      (d) => parseFloat(document.querySelector("#distance").textContent) > d + 0.65,
      initial,
    );
    await page.keyboard.up("w");
    await page.getByRole("button", { name: "Pause", exact: false }).click();
    assert.equal(await page.locator("#status").textContent(), "Paused");
    await page.getByRole("button", { name: "Reset simulation" }).click();
    await page.waitForFunction(() => document.querySelector("#clock").textContent === "0.0 s");
    assert.equal(await page.locator("#distance").textContent(), "0.00 m");
    assert.equal(meshAttempts, 2, "the interrupted robot mesh download was retried");
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
});

test("SMPL replay completes and returns to manual operation", { timeout: 220_000 }, async () => {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE || undefined,
    args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
  });
  try {
    const page = await browser.newPage();
    await page.goto(process.env.TELEMIMIC_URL || "http://127.0.0.1:4173/");
    for (const name of ["Dance", "Wave", "Walk"]) {
      await page.getByRole("button", { name, exact: true }).click();
      await page.waitForFunction(
        () => document.querySelector("#status").textContent === "Live simulation",
        null,
        { timeout: 120000 },
      );
      assert(await page.locator("#reference-panel").isVisible());
      await page.waitForFunction(
        () =>
          ["Replay complete", "G1 down", "Load failed"].includes(
            document.querySelector("#status").textContent,
          ),
        null,
        { timeout: 60000 },
      );
      assert.equal(await page.locator("#status").textContent(), "Replay complete");
    }
    await page.getByRole("button", { name: "Teleoperate", exact: true }).click();
    await page.waitForFunction(
      () =>
        document.querySelector("#status").textContent === "Live simulation" &&
        document.querySelector("#reference-panel").hidden,
    );
    assert(await page.locator('[data-key="w"]').isEnabled());
  } finally {
    await browser.close();
  }
});
