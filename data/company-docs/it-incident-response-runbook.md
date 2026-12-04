# IT Incident Response Runbook

Last updated: July 8, 2026

This runbook tells the IT, Engineering, and Security teams at Harbor & Pine Outfitters what to do when something goes wrong with our systems. An incident is any event that stops or degrades a service that customers or employees depend on, or that may expose company or customer data. Examples include the website being down, the point-of-sale system failing in stores, a ransomware alert, or a lost laptop with customer data on it.

## Severity levels

Assign a severity as soon as the incident is declared. When unsure, choose the higher severity; it is easy to lower it later.

| Severity | Description | Examples | Response time | Status updates |
|---|---|---|---|---|
| SEV1 | Critical impact on customers or revenue, or confirmed data breach | Website down, all stores unable to take payments | 15 minutes | Every 30 minutes |
| SEV2 | Major feature broken or many users affected | Checkout errors for some customers, warehouse system down | 30 minutes | Every hour |
| SEV3 | Minor impact with a workaround | One store printer down, slow search | 4 hours | Daily |
| SEV4 | Cosmetic or internal-only issue | Typo on a product page | Next business day | Not required |

Response time is the time from the first alert to an on-call engineer starting work.

## Roles

Every SEV1 and SEV2 incident has three roles, filled by different people when possible:

- **Incident Commander**: leads the response, makes decisions, and assigns tasks. The Incident Commander does not fix the problem directly.
- **Communications Lead**: posts status updates to the incident channel, to Customer Support, and to store managers, and drafts any customer-facing message.
- **Scribe**: keeps a timeline of actions and findings in the incident document.

The on-call engineer who receives the first alert is the Incident Commander until they hand the role to someone else.

## Step by step

1. **Declare.** Create an incident in the on-call tool. This opens a chat channel named inc-YYYYMMDD-short-name and an incident document.
2. **Assess.** Decide the severity, what is affected, and when it started.
3. **Assemble.** Page the people needed. For SEV1, page the Engineering Manager on call as well.
4. **Stabilize.** Focus first on restoring service, for example by rolling back the last deployment or switching to the backup payment route. Finding the root cause can wait.
5. **Communicate.** Post updates on the schedule in the severity table, even if nothing has changed.
6. **Resolve.** Close the incident when the service is working normally and monitoring has been stable for 30 minutes.

## Security and data incidents

If an incident may involve customer personal information, the Incident Commander must notify the Privacy Officer within 24 hours, and within 1 hour for a SEV1. Do not delete logs, wipe machines, or contact the attacker. Disconnect affected laptops from the network but leave them powered on, so evidence is kept. Only the Privacy Officer and Legal decide whether customers or regulators are notified.

## Lost or stolen devices

A lost or stolen company laptop or phone is a SEV3 at minimum, and a SEV2 if it may contain customer data. Report it to the IT Service Desk at extension 4357 right away. IT locks the device remotely and resets the employee's passwords.

## After the incident

Every SEV1 and SEV2 needs a written postmortem within 5 business days of resolution. Postmortems are blameless: they describe what happened and how systems and processes can improve, not who made a mistake. Each postmortem lists action items with an owner and a due date. The IT Director reviews open action items every two weeks.

## On-call expectations

On-call engineers must be able to respond within the response times above, carry a charged laptop, and have network access. On-call shifts last one week, starting Monday at 10 a.m. Pacific.

## Playbooks for common incidents

### Website or checkout down

1. Check the status dashboard to confirm the problem is not only on your own network.
2. Look at the deployment log. If a release went out in the last 2 hours, roll it back first and investigate later.
3. If payments are failing, switch to the backup payment route from the payments admin console. Only IT administrators with hardware security keys can do this.
4. Ask the Communications Lead to post a banner on the website and to tell Customer Support what to say to customers.

### Stores cannot take payments

1. Confirm with at least two stores, so a single store's internet problem is not treated as a company-wide outage.
2. Tell store managers to switch registers to offline mode. Offline mode stores card transactions for up to 24 hours and sends them when the connection returns. Offline transactions are limited to $500 each.
3. If offline mode is not working, stores may take cash only and must post the sign from the store emergency binder.

### Phishing email reported by several employees

1. Ask the reporters not to click links or reply.
2. Remove the message from all mailboxes with the email admin tool.
3. Check sign-in logs for anyone who entered a password on the fake page, and reset those accounts and their MFA right away.
4. Raise the severity to SEV2 if any account was taken over.

### Ransomware alert on a laptop

1. Disconnect the laptop from the network, but leave it powered on.
2. Treat the incident as SEV1 until IT Security confirms it is contained.
3. Do not pay, contact, or reply to the attacker. Legal and the IT Director make all decisions about outside contacts.

## Practice

The IT team runs a tabletop exercise every quarter using one of the playbooks above. New on-call engineers must shadow one full on-call week before taking their first shift alone.
