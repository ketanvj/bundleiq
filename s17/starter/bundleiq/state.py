from typing import TypedDict


class BundleIQState(TypedDict):
    customer_message:  str
    response:          str
    history:           list[dict]
    query_type:        str
    retrieved_docs:    list[str]
    specialist:        str
    compliance_status: str
    blocked_reason:    str    # "" = clean; "injection" or "pii" = blocked by guard
    trai_citations:    list[str]  # S16: TRAI/regulatory sources cited by tier2 checker
