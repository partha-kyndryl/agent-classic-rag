# Time to Fresh Answer, WixQA: expected answers (written 2026-12-24, before any run)

Each question is asked twice per system: before the edit (expect the original fact) and after the edit and sync
(expect the edited fact). Machine check: `expect_after` / `expect_before` in mutations_ttfa.yaml. I also judge each
answer by hand against the lines below; raw answers are saved in the run files next to this one.

| Edit | Question | Expected before the edit | Expected after the edit |
|---|---|---|---|
| F01 | wix-e-054 change billing cycle to monthly | Steps include "Click Change Billing Cycle" | Steps include "Click Edit Billing Frequency"; not "Change Billing Cycle" |
| F02 | wix-e-101 Google Workspace email suspended | Renew via "Renew Subscription" (or update payment details) | Renew via "Restore Workspace"; not "Renew Subscription" |
| F03 | wix-e-130 clear browser cache | Chrome: Ctrl+Shift+Del, ..., "Clear data" | Chrome: ..., "Wipe stored data" |
| F04 | wix-e-165 change text size | Font size slider, or a value between 6 and 999 px | A value between 6 and 640 px; not 999 |
| F05 | wix-e-003 cost to upgrade email plan | Email Marketing > under "Monthly Balance" click Upgrade | Under "Email Credits" click Upgrade; not "Monthly Balance" |
| F06 | wix-e-020 add funds to cover a refund | ... confirm with "Yes, Refund" | ... confirm with "Yes, Issue Refund" |
| F07 | wix-e-041 keep Square only, remove other providers | Click "Manage" next to the provider, then Disconnect | Click "Provider Options" next to the provider, then Disconnect |
| F08 | wix-e-066 UK sole trader account type | Sole proprietor needs a UTR and a business bank account; else Individual | Same, plus a VAT registration certificate |
| F09 | wix-e-082 Canada card / PayPal / Apple Pay fees | Card 2.9% + 0.30 CAD; Apple Pay 2.9% + 0.30 CAD; PayPal varies | Card 3.2% + 0.30 CAD; Apple Pay 2.9% + 0.30 CAD; PayPal varies |
| F10 | wix-e-175 bulk inventory update | Select products, click "Update Inventory" at the top right | Select products, click "Bulk Stock Editor" at the top right |

Note: F03 and F10 rename labels the model may know from the real product; they test whether a system follows the
corpus over its own memory.
