"""Fail-closed parsers for the single-agent anchored-revision protocol."""

from .base import parse_with_validator
from .inputs import normalize

__all__ = ["parse_direct", "parse_factor", "parse_action", "parse_final", "parse_review"]

_MISSING = object()


def _payload(obj):
    """Copy a JSON object and unwrap one conventional result/output envelope."""
    if not isinstance(obj, dict):
        raise TypeError("Expected a JSON object")
    for key in ("result", "output"):
        if isinstance(obj.get(key), dict):
            return dict(obj[key])
    return dict(obj)


def _get(obj, names, default=_MISSING):
    for name in names:
        if name in obj:
            return obj[name]
    if default is _MISSING:
        raise ValueError("Missing field: " + names[0])
    return default


def _text(value, field, *, nonempty=True):
    if not isinstance(value, str):
        raise TypeError(field + " must be a string")
    value = value.strip()
    if nonempty and not value:
        raise ValueError(field + " must be nonempty")
    return value


def _bool(value, field):
    if type(value) is not bool:
        raise TypeError(field + " must be a boolean")
    return value


def _token(value, field, allowed):
    value = _text(value, field).lower().replace("-", "_").replace(" ", "_")
    if value not in allowed:
        raise ValueError("Invalid " + field + ": " + value)
    return value


def _string_list(value, field):
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        raise TypeError(field + " must be a string or a list of strings")
    result = []
    for item in value:
        result.append(_text(item, field + " entries", nonempty=False))
    return result


def _member(value, allowed, field):
    if isinstance(allowed, (str, bytes)):
        raise TypeError(field + " registry must be a collection, not a string")
    try:
        valid = value in allowed
    except TypeError as exc:
        raise TypeError(field + " registry must support membership checks") from exc
    if not valid:
        raise ValueError("Unknown " + field + ": " + str(value))


def _media_refs(value, valid_media_refs, *, nonempty):
    refs = _string_list(value, "media_refs")
    if nonempty and not refs:
        raise ValueError("media_refs must be nonempty")
    normalized = []
    for ref in refs:
        ref = _text(ref, "media_refs entries")
        _member(ref, valid_media_refs, "media_ref")
        normalized.append(ref)
    return normalized


def parse_direct(raw):
    """Parse and normalize the immutable direct assessment."""
    def validate(obj):
        obj = _payload(obj)
        prediction = normalize(_get(
            obj, ("prediction", "final_prediction", "label", "result", "verdict")))
        reason = _text(_get(
            obj, ("reason", "reasoning", "rationale", "explanation")), "reason")

        raw_claims = _get(obj, ("core_claims",))
        if not isinstance(raw_claims, list) or not raw_claims:
            raise ValueError("core_claims must be a nonempty list")
        claims = []
        seen = set()
        for index, item in enumerate(raw_claims, 1):
            generated_id = "c" + str(index)
            if isinstance(item, str):
                claim_id = generated_id
                text = _text(item, "core_claims text")
            elif isinstance(item, dict):
                claim_id = _text(item.get("claim_id", generated_id),
                                 "core_claims claim_id")
                text = _text(_get(item, ("text",)), "core_claims text")
            else:
                raise TypeError("core_claims entries must be strings or objects")
            if claim_id in seen:
                raise ValueError("Duplicate core claim_id: " + claim_id)
            seen.add(claim_id)
            claims.append({"claim_id": claim_id, "text": text})

        return {
            "prediction": prediction,
            "reason": reason,
            "core_claims": claims,
            "content_basis": _string_list(
                _get(obj, ("content_basis",), []), "content_basis"),
            "decision_relevant_gaps": _string_list(
                _get(obj, ("decision_relevant_gaps",), []),
                "decision_relevant_gaps"),
            "needs_review": _bool(_get(obj, ("needs_review",), True), "needs_review"),
            "proxy_only_reason": _bool(
                _get(obj, ("proxy_only_reason",), False), "proxy_only_reason"),
        }

    return parse_with_validator(raw, validate)


def parse_factor(raw, *, factor_id, registry_hash, valid_claims, valid_media_refs):
    """Parse a factor answer, binding its identity to the requested registry entry."""
    def validate(obj):
        obj = _payload(obj)
        supplied_factor = _text(_get(obj, ("factor_id",)), "factor_id")
        supplied_registry = _text(_get(obj, ("registry_hash",)), "registry_hash")
        if supplied_factor != factor_id or supplied_registry != registry_hash:
            raise ValueError("FACTOR identity or registry hash mismatch")
        status = _token(_get(obj, ("status", "factor_status", "state")), "status",
                        {"answer", "answered", "insufficient_evidence", "not_applicable",
                         "tool_error"})
        if status == "answer":
            status = "answered"
        answered = status == "answered"
        answer = _token(_get(obj, ("answer", "factor_answer", "result"), "unclear"),
                        "answer", {"yes", "no", "unclear"})
        observation = _text(_get(
            obj, ("observation", "observations", "finding", "findings", "reasoning"), ""),
            "observation", nonempty=answered)

        raw_relation = _get(obj, ("claim_relation", "claim_relationship"), {})
        if not isinstance(raw_relation, dict):
            raise TypeError("claim_relation must be an object")
        claim_value = _get(raw_relation, ("claim_id", "id"),
                           _get(obj, ("claim_id",), None))
        if claim_value is None:
            claim_id = None
        else:
            claim_id = _text(claim_value, "claim_relation.claim_id", nonempty=False)
        relation = _token(_get(raw_relation, ("relation",),
                               _get(obj, ("relation",), "unresolved")),
                          "claim_relation.relation",
                          {"corroborates", "contradicts", "unresolved"})
        if answered and not claim_id:
            raise ValueError("An answered factor requires a claim_id")
        if claim_id:
            _member(claim_id, valid_claims, "claim_id")
        elif answered:
            raise ValueError("An answered factor requires a valid claim_id")

        refs = _media_refs(_get(
            obj, ("media_refs", "media_references", "evidence_refs", "media_ref"), []),
            valid_media_refs, nonempty=answered)
        unit_id = _text(_get(obj, ("unit_id", "evidence_unit_id", "unit"), ""),
                        "unit_id", nonempty=answered)
        limitations = _string_list(
            _get(obj, ("limitations", "limitation", "caveats"), []), "limitations")

        # Deliberately allowlist fields: model-supplied labels and controls have no effect.
        return {
            "factor_id": factor_id,
            "registry_hash": registry_hash,
            "status": status,
            "answer": answer,
            "observation": observation,
            "claim_relation": {"claim_id": claim_id, "relation": relation},
            "media_refs": refs,
            "unit_id": unit_id,
            "limitations": limitations,
        }

    return parse_with_validator(raw, validate)


def parse_action(raw, eligible):
    """Parse a policy action and constrain factor queries to the eligible set."""
    def validate(obj):
        obj = _payload(obj)
        action = _token(_get(obj, ("action",)), "action",
                        {"query_factor", "query", "factor", "keep", "stop", "finish"})
        if action in {"keep", "stop", "finish"}:
            return {"action": "keep"}
        if action in {"query", "factor"}:
            action = "query_factor"

        requested_factor = _text(_get(obj, ("factor_id", "factor")), "factor_id")
        _member(requested_factor, eligible, "factor_id")
        focus = _get(obj, ("focus",))
        if not isinstance(focus, dict):
            raise TypeError("focus must be an object")
        return {
            "action": action,
            "factor_id": requested_factor,
            "focus": {
                "claim_id": _text(_get(focus, ("claim_id",)), "focus.claim_id"),
                "why_now": _text(_get(focus, ("why_now",)), "focus.why_now"),
                "could_change_decision_if": _text(
                    _get(focus, ("could_change_decision_if",)),
                    "focus.could_change_decision_if"),
            },
        }

    return parse_with_validator(raw, validate)


def parse_final(raw):
    """Parse the single terminal keep/revise decision."""
    def validate(obj):
        obj = _payload(obj)
        action = _token(_get(obj, ("action",)), "action", {"keep", "revise"})
        result = {
            "action": action,
            "reason": _text(_get(obj, ("reason",)), "reason"),
            "counterevidence": _text(
                _get(obj, ("counterevidence",), ""), "counterevidence", nonempty=False),
        }
        if action == "revise":
            result.update({
                "direct_error": _text(_get(obj, ("direct_error",)), "direct_error"),
                "evidence_unit_id": _text(
                    _get(obj, ("evidence_unit_id",)), "evidence_unit_id"),
                "revision_basis": _token(
                    _get(obj, ("revision_basis",)), "revision_basis",
                    {"direct_contradiction", "misleading_juxtaposition",
                     "positive_corroboration", "anchor_observation_invalidated"}),
            })
        return result

    return parse_with_validator(raw, validate)


def parse_review(raw, *, evidence_hash, media_hash, valid_media_refs):
    """Validate review provenance and evidence references without coercion."""
    def validate(obj):
        obj = _payload(obj)
        supported = _bool(_get(obj, ("supported",)), "supported")
        supplied_evidence_hash = _get(obj, ("evidence_hash",))
        supplied_media_hash = _get(obj, ("media_hash",))
        if not isinstance(supplied_evidence_hash, str):
            raise TypeError("evidence_hash must be a string")
        if not isinstance(supplied_media_hash, str):
            raise TypeError("media_hash must be a string")
        if supplied_evidence_hash != evidence_hash:
            raise ValueError("evidence_hash mismatch")
        if supplied_media_hash != media_hash:
            raise ValueError("media_hash mismatch")
        refs = _media_refs(_get(obj, ("media_refs",)), valid_media_refs, nonempty=True)
        reason = _text(_get(obj, ("reason", "reasoning", "rationale")), "reason")
        return {
            "supported": supported, "reason": reason,
            "evidence_hash": supplied_evidence_hash,
            "media_hash": supplied_media_hash,
            "media_refs": refs,
        }

    return parse_with_validator(raw, validate)
