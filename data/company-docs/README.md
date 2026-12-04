# Harbor & Pine Outfitters company documents

This folder holds 30 internal and customer-facing documents for the fictional outdoor-gear retailer Harbor & Pine Outfitters, used for retrieval and question-answering exercises. All text is original and fictional, written for this course; any resemblance to real companies or policies is coincidental. Licensed under CC BY 4.0.

HTML files include `<nav>` and `<footer>` boilerplate that loaders should strip. Some facts are repeated across documents with the same values, and two pairs of documents differ by date or scope (holiday vs. standard returns; international vs. domestic shipping).

## Documents

Markdown:

- `returns-policy.md` - Standard 60-day return window, Trail Tested promise, final sale items, refund timing.
- `holiday-returns-2026.md` - Holiday 2026 notice extending returns for November 1 to December 24 purchases to January 31, 2027.
- `warranty-policy.md` - Warranty coverage by product (table), claim process, common claim examples.
- `repair-services.md` - Repair Center turnaround, paid repair price list, estimates, what cannot be repaired.
- `shipping-policy-domestic.md` - U.S. shipping methods, rates, free shipping threshold, restricted items, peak cutoffs.
- `international-shipping.md` - Countries served, 7-21 business day delivery, rates, duties, international returns.
- `price-adjustment-policy.md` - 14-day price adjustment rule, exclusions, examples.
- `loyalty-program-terms.md` - Pine Points tiers (table), earning, rewards, expiration.
- `gift-cards.md` - Physical and e-gift cards, fees, balances, lost cards.
- `privacy-policy.md` - Data collected, sharing, retention table, cookies, customer rights.
- `account-data-deletion.md` - Deletion requests, 14-day grace period, what is kept.
- `order-changes-cancellations.md` - 30-minute change window, order statuses, cancellations, pre-orders.
- `care-guide-tent.md` - Cleaning, drying, and storing the Ridgeline 2P Tent.
- `care-guide-down-jacket.md` - Washing, drying, and storing the Basecamp Down Jacket.
- `care-guide-water-filter.md` - Backflushing, freezing, and cartridge replacement for the Cascade Water Filter.
- `care-guide-camp-stove.md` - Safe use, cleaning, and O-ring care for the Ember Camp Stove.
- `hr-pto-policy.md` - Employee handbook: PTO accrual (table), carryover, sick leave, holidays.
- `hr-travel-expense-policy.md` - Booking rules, hotel and meal limits (table), reimbursement, approvals.
- `it-password-mfa-policy.md` - Password length, password manager, MFA methods, lockout.
- `it-incident-response-runbook.md` - Severity levels (table), roles, steps, playbooks, postmortems.

HTML:

- `care-guide-footwear.html` - Cleaning, drying, and replacing TrailRunner GTX Shoes.
- `care-guide-merino.html` - Washing, drying, and storing the Pine Merino Base Layer.
- `spec-sheet-ridgeline-2p-tent.html` - Ridgeline 2P Tent (HP-TENT-2P) specifications.
- `spec-sheet-summit-45l-pack.html` - Summit 45L Pack (HP-PACK-45) specifications and sizes.
- `spec-sheet-drift-20f-sleeping-bag.html` - Drift 20F Sleeping Bag (HP-BAG-20F) ratings, sizes, materials.
- `spec-sheet-ember-camp-stove.html` - Ember Camp Stove (HP-STOVE-EMB) performance and fuel.
- `spec-sheet-alpine-trekking-poles.html` - Alpine Trekking Poles (HP-POLE-ALP) specifications and parts.
- `sizing-guide.html` - Size tables for jackets, base layers, shoes, and packs.
- `store-hours-locations.html` - Four store locations, hours, services, holiday and support hours.
- `faq.html` - Short answers to common customer questions.

## Evaluation set

`golden_qa.jsonl` has 40 questions with reference answers, source documents, and a verbatim supporting quote from the first source document. Types: 22 `lookup`, 6 `multi_doc`, 5 `table`, 3 `conflict`, 4 `unanswerable` (answer "The documents do not say.").
