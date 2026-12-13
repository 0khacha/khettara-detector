# Data licences

Sources used to produce the released annotations and results, with the terms read at the source on 2026-12-08.

| Source | Terms (as read) | Required notice |
|---|---|---|
| CORONA KH-4B, frame DS1110-2221DF004 (USGS EROS, Declassified Satellite Imagery - 1, doi:10.5066/F78P5XZM) | Product page: "Sources/Usage: Public Domain"; declassified by Executive Order 12951 in 1995. USGS policy: "USGS-authored or produced data and information are considered to be in the U.S. Public Domain." | USGS asks for credit; used here: "USGS EROS, declassified imagery". |
| KH-9 HEXAGON, frames D3C1216-100126A021 and A022 (USGS EROS, Declassified Satellite Imagery - 3) | The Declass 3 product page could not be retrieved on 2026-12-08 (access refused to automated requests); its terms were therefore not read. Distributed by USGS EROS through EarthExplorer like Declass 1. | "USGS EROS, declassified imagery". |
| Sentinel-2 L2A (Copernicus) | Legal notice on the use of Copernicus Sentinel Data: free, full and open access; reproduction, distribution, communication to the public, adaptation, modification and combination allowed. | "Contains modified Copernicus Sentinel data 2026". |
| Copernicus DEM GLO-30 | Licence for the Copernicus WorldDEM-30: non-exclusive rights of reproduction, distribution, communication to the public, adaptation and modification, free of charge, worldwide. | For adapted data: "produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved". |

Not used: Google Earth / Google Maps and Esri basemaps (their terms forbid deriving data). OpenStreetMap (ODbL) and GeoNames (CC BY 4.0) were used only for the `places` layer of the working files, which is not released (`scripts/export_release.py` drops it).

Released: code and the U-Net weights in `models/` under MIT (`LICENSE`); annotations under CC BY 4.0 (`LICENSE-annotations.md`). Imagery released: only the quick-demo tile `sample/corona_jorf_1970_sample.png` (a crop of CORONA DS1110-2221DF004 strip c, public domain, credit "USGS EROS, declassified imagery") and the figures in `docs/`. The README figure `docs/assets/change_2026.png` shows Sentinel-2 2026 and carries the notice "Contains modified Copernicus Sentinel data 2026" in its caption.

## Sources read
- USGS EROS, Declassified Satellite Imagery - 1: https://www.usgs.gov/centers/eros/science/usgs-eros-archive-declassified-data-declassified-satellite-imagery-1
- USGS copyrights and credits: https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits
- Copernicus Sentinel data legal notice: https://sentinels.copernicus.eu/documents/247904/690755/Sentinel_Data_Legal_Notice
- Copernicus DEM licence: https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/DEM/resources/license/License-COPDEM-30.pdf
