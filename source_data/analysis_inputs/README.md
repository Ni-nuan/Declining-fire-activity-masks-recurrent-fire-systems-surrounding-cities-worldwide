# Analysis inputs

These tables support selected statistical checks and record frozen selections. The separate [manifest](manifest.csv) identifies each file's archive origin, upstream SHA-256, producing and consuming script, public SHA-256, byte size, columns and units. CSV files with `.gz` are compressed UTF-8 text. The existing paper-display manifest covers a separate set of files.

| Directory | Contents |
| --- | --- |
| `annual/` | Unit densities and study strata, frozen classifications, early/later counts, and the calendar candidates and overlap areas used for eligibility |
| `matching/` | The 302 final pair identifiers, projected control translations, matching diagnostics and shared local fire seasons by pathway |
| `administrative/` | Focal cohort, core ADM2 and structured boundary exceptions, development-period portfolio memberships and budgets, and later ADM2 extent and balance tables |
| `weather/` | 500 frozen global selections of compatible tile calendars |
| `spatial/` | Fire-season threshold registry for the development and extended spatial displays |
| `air_quality/` | The 12 fixed urban centers and receiver grid supports, VIIRS file identities, lag and bootstrap design, and screened station dates before the final common-day join |

Public projections are limited to the analytical fields needed for this audit. Original provider records are retrieved separately. See [data sources](../../DATA_SOURCES.md) and the [replay instructions](../../REPRODUCIBILITY.md).
