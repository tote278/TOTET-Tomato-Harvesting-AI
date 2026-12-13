"""Resolve fruit-pedicel relationships only from explicit reviewed annotations."""
from dataclasses import dataclass

from annotation_schema import AnnotationError


@dataclass(frozen=True)
class AssociationResult:
    status: str
    fruit_id: str | None
    pedicel_id: str | None
    reason: str


def associate_pedicel(record: dict, fruit_id: str, pedicel_id: str | None) -> AssociationResult:
    fruits = {row.get("fruit_id") for row in record.get("fruits", [])}
    if fruit_id not in fruits:
        raise AnnotationError(f"unknown fruit_id: {fruit_id}")
    structure = next((row for row in record.get("structures", []) if row.get("part_id") == pedicel_id), None)
    if structure is None or structure.get("part_type") != "pedicel":
        reason = "No explicitly annotated fruit pedicel" if structure is None else "Nearby peduncle/petiole is not a pedicel"
        return AssociationResult("PEDICEL_AMBIGUOUS", fruit_id, None, reason)
    match = next((row for row in record.get("associations", []) if row.get("fruit_id") == fruit_id and row.get("pedicel_id") == pedicel_id), None)
    if match is None or match.get("status") != "verified":
        return AssociationResult("PEDICEL_AMBIGUOUS", fruit_id, pedicel_id, "Relationship lacks reviewed fruit_id ↔ pedicel_id evidence")
    try:
        validate = record.get("association_validation")
        if validate is False:
            raise AnnotationError("association validation failed")
    except AnnotationError:
        raise
    return AssociationResult("VERIFIED", fruit_id, pedicel_id, "Exact relationship has explicit reviewed evidence")
