# Figure and table source data

`manifest.csv` identifies the display, file, original frozen result path, generator, row count, units, SHA-256, and field names for every file. Values retain the original precision. Main figures have subdirectories keyed to their panel letters. Multi-panel supplemental figures retain files for both or all of their constituent displays.

The Fig. 1A trend table omits one historical workflow-status column. The numerical fields are unchanged. Its manifest checksum identifies the distributed version.

Dates headed `year` in Atlas products are fire-season labels. UTC analysis periods are identified in the VIIRS and monitor tables. Ratios and shares use 0–1 units unless the column or manifest names percentage units. Confidence limits and resampling statistics are named in the header. PM₂.₅ slopes and their intervals use micrograms per cubic meter per 100 megawatts of wind-aligned fire radiative power. Administrative percentages use the named, assigned extent denominator indicated in each table. Positive `n` fields give the corresponding observations, cities, units or pairs for the recorded comparison.

Point coordinates describe analyzed urban centers. The geographic polygons and raw observations needed for display reconstruction come from the providers in [DATA_SOURCES.md](../DATA_SOURCES.md). The release does not distribute their raw tiles, individual fire paths, gridded hourly data or full station records.
