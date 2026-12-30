# Changelog

## Unreleased

- Compare class IDs on exactly matching MAT cubes with `labels` and `audit --check-labels`. Report changed positive support separately, the first conflicting IDs and their enclosing bounds.
- Reject ambiguous, misaligned or lossy label maps before comparing. The existing `--check-masks` and default CSV schema are unchanged.
