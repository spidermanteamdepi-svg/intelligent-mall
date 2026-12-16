# Decisions needed before connecting live systems

These are production blockers; defaults are provisional.

| Decision | Draft default | Confirm with |
|---|---|---|
| Existing backend/database and site IDs | PostgreSQL; UUID site IDs | Backend owner |
| Mall display timezone | Africa/Cairo | Mall operator |
| Actual source systems and credentials | None assumed: POS, customer/order, CCTV/VMS, parking/waste sensors, weather | IT/integration owner |
| Canonical IDs | Stable IDs for cameras, zones, stalls, bins, stores and products | Data/operations owner |
| Media and personal data | No media in SQL; controlled object store only; pseudonymous customer keys | Security/privacy owner |
| Fire alert recipients and response | Near-real-time fire/security; named human acknowledgement | Safety/operations owner |
| Model artifacts and rollback | Record immutable version and threshold per prediction | ML owner |
| Sales model | Demonstration only: UK online retailer 2009–2011; retrain on mall POS, currency, returns and promotions | Data/business owner |
| Crowd model | Würzburg street-counter proxy; obtain mall entrance/zone counts and local weather | Data/operations owner |
| Recommendations | Instacart product IDs; map mall catalog and define consent/opt-out | Commerce/privacy owner |
| Waste | Confirm classes, bin IDs, data source, fullness units and pickup workflow | Facilities owner |

## Minimum pilot checklist
- One site and zone have stable IDs and owners.
- Every source event has entity ID, observed time and source event ID.
- Alert owner, escalation, stale-feed and failure behavior are agreed.
- Retention, access, audit and customer opt-out requirements are approved.
- Models are evaluated on representative local data before operational reliance.

## Workspace findings
Fire/smoke is a research-grade fire/smoke/safe image classifier; its guide says it is not certified for life-safety use. Parking classifies one pre-cropped stall and has no stable physical stall/camera IDs in its training export. Sales and crowd training data are not mall data. Recommendation uses Instacart IDs. Waste weights exist but a confirmed inference contract and fullness semantics were not found.
