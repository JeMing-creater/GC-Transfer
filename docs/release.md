# Release boundary

This directory is the local source package for GCM Class. The repository owner
selects and applies the source license before publication. The upstream DINOv3
license governs upstream code and weights. The package expects a user-provided
checkout and weight file, and the upstream materials are kept external.

Release the source, tests, manifest template and documentation. Keep local
runs, checkpoint files, patient manifests, clinical volumes and cached features
in their private storage. The public example generates entirely synthetic
NIfTI files at runtime.

The original study's internal comparison used a retrospectively adjusted
split. A historical result needs to be reported with that split provenance.
A new cohort should supply a patient-level split fixed before model access
to the held-out test cases.
