import { test, expect } from "@playwright/test";

test("dashboard renders data, prediction and explanation in a browser", async ({ page }) => {
  await page.goto("http://127.0.0.1:5173");
  await expect(page.getByRole("heading", { name: "Customer churn analysis" })).toBeVisible();
  await expect(page.getByText("7,043", { exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Model evaluation" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Confusion matrix" })).toBeVisible();
  await page.locator("#field-PhoneService").selectOption("No");
  await expect(page.locator("#field-MultipleLines")).toHaveValue("No phone service");
  await page.locator("#field-InternetService").selectOption("No");
  await expect(page.locator("#field-OnlineSecurity")).toHaveValue("No internet service");
  await page.getByRole("button", { name: "Generate prediction" }).click();
  await expect(page.getByText("PREDICTION COMPLETE")).toBeVisible({ timeout: 30000 });
  await page.getByRole("button", { name: "Explain prediction" }).click();
  await expect(page.getByText(/Estimated Shapley contributions/)).toBeVisible({ timeout: 65000 });
});
