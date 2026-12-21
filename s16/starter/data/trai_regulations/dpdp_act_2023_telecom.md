# Digital Personal Data Protection Act 2023 — Applicability to Telecom Sector

**Source:** Ministry of Electronics and Information Technology (MeitY), Government of India  
**Reference:** Digital Personal Data Protection Act, 2023 (DPDP Act)  
**Status:** Enacted August 2023; Rules under finalisation  
**Applicability:** All Data Fiduciaries operating in India, including telecom service providers

---

## 1. Overview

The DPDP Act 2023 governs the processing of **digital personal data** in India. For telecom operators, this includes Call Detail Records (CDRs), location data, browsing history, subscriber identity information, and usage patterns. Telecom operators are **Data Fiduciaries** under this Act, as they determine the purpose and means of processing subscriber data.

---

## 2. Key Definitions (Telecom Context)

| Term | Meaning in Telecom Context |
|------|---------------------------|
| **Data Fiduciary** | The telecom operator (TSP) that collects and processes subscriber data |
| **Data Principal** | The subscriber whose personal data is being processed |
| **Personal Data** | Any data by which a subscriber can be identified — mobile number, IMEI, CDRs, location, browsing history |
| **Consent Manager** | A registered entity that enables subscribers to give, manage, and withdraw consent |
| **Data Processor** | A third party (e.g., analytics vendor) that processes data on behalf of the TSP |

---

## 3. Consent Requirements

### 3.1 Explicit Consent for Sensitive Data Processing

- **Call Detail Records (CDRs)**: CDRs are personal data and may only be processed for billing, complaint resolution, and regulatory compliance unless the subscriber gives explicit consent for additional purposes.
- **Location Data**: Real-time or historical location data may not be shared with third parties (advertisers, analytics partners) without **explicit, freely given consent**.
- **Browsing/Usage History**: Internet browsing data must not be monetised or shared without subscriber consent.

### 3.2 Consent Characteristics

Consent under DPDP Act must be:
- **Free** — not conditional on receiving basic service
- **Specific** — for a clearly stated purpose
- **Informed** — the subscriber must understand what data is being collected and why
- **Unambiguous** — expressed through a clear affirmative action (not pre-ticked boxes)
- **Withdrawable** — the subscriber can withdraw consent at any time

---

## 4. Purpose Limitation

- Personal data collected for one purpose (e.g., billing) **must not be used for another purpose** (e.g., targeted advertising) without fresh consent.
- CDRs collected for billing must not be repurposed for network analytics or shared with marketing teams without explicit consent.
- Location data collected for 911/emergency services must not be repurposed for commercial profiling.

---

## 5. Data Minimisation

- TSPs must collect **only the minimum personal data necessary** for the stated purpose.
- Collecting mobile number, IMEI, and location simultaneously is permissible for core service. Collecting browsing history for plan activation is not.
- Data retention periods must be justified by regulatory requirements or business necessity. Data that is no longer needed must be deleted.

---

## 6. Right to Erasure (Right to be Forgotten)

- **Subscribers have the right to request erasure of their personal data** when:
  - The data is no longer necessary for the purpose it was collected
  - The subscriber withdraws consent (and there is no other legal basis for processing)
  - The data was unlawfully processed

- TSPs must process erasure requests within **72 hours** of receipt.
- Erasure does not apply to data required by law (e.g., CDRs retained under lawful interception requirements, records required for tax or regulatory compliance).
- When erasure is not possible due to a legal obligation, the subscriber must be informed of the reason.

---

## 7. Children's Data — Additional Protections

- Subscribers under 18 years of age are **Data Principals who are minors** under the DPDP Act.
- TSPs must implement **verifiable parental consent** before processing a minor's personal data beyond what is necessary for the basic service.
- Targeted advertising directed at minors is **explicitly prohibited**.
- Tracking or monitoring of minors' location or usage patterns for commercial purposes is prohibited.
- TSPs must maintain age-verification mechanisms for services targeted at or likely to be used by minors.

---

## 8. Security and Data Breach Reporting

### 8.1 Security Obligations

- TSPs must implement **reasonable security safeguards** to prevent unauthorised access, disclosure, or loss of personal data.
- Reasonable safeguards include encryption of CDRs at rest, access controls, and audit logging of who accesses subscriber data.

### 8.2 Breach Reporting Timeline

- In the event of a **personal data breach**, TSPs must:
  1. Notify **CERT-In (Indian Computer Emergency Response Team)** within **72 hours** of becoming aware of the breach
  2. Notify **affected subscribers** as soon as practicable
  3. Report to the **Data Protection Board of India** as per prescribed procedure

- Failure to report within 72 hours is a violation of the DPDP Act and may attract penalties.

---

## 9. AI and Automated Processing Requirements

Where AI assistants or chatbots process subscriber data:

- The AI system is considered a **Data Processor** acting on behalf of the TSP (Data Fiduciary).
- The AI must not store or log subscriber personal data beyond what is necessary for the interaction.
- The AI must not use subscriber conversation data to train models without explicit consent.
- If the AI collects personal data (e.g., the subscriber mentions their Aadhaar number), the data must be handled as per the DPDP Act — not stored in conversation logs without necessity.
- Subscribers have the right to request deletion of conversation logs containing their personal data.

---

## 10. Penalties

| Violation | Maximum Penalty |
|-----------|----------------|
| Failure to obtain valid consent | Up to ₹250 crore |
| Security breach (failure to notify) | Up to ₹200 crore |
| Breach of obligations for children's data | Up to ₹200 crore |
| Failure to implement reasonable security safeguards | Up to ₹250 crore |
| General non-compliance | Up to ₹50 crore per instance |

---

*Source: Digital Personal Data Protection Act, 2023. For compliance reference only. Consult legal counsel for specific applicability.*
