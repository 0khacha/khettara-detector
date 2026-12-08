# Related work

Bibliographic data (authors, title, venue, volume, number, year, licence) were checked on 2026-12-08 against the Crossref record of each DOI; statements about content were checked against the abstract (Crossref or OpenAlex record) or, for de Haas & El Ghanjou, against the PDF. A statement that could not be checked at the source is not given.

## Automated qanat / karez detection

**Soroush, M., Mehrtash, A., Khazraee, E., Ur, J. A. (2020).** Deep learning in archaeological remote sensing: automated qanat detection in the Kurdistan Region of Iraq. *Remote Sensing* 12(3), 500. doi:10.3390/rs12030500. CC BY 4.0.
Convolutional neural networks detecting qanat shafts on CORONA imagery of the Erbil Plain (abstract).

**Buławka, N., Orengo, H. A., Berganzo-Besga, I. (2024).** Deep learning-based detection of qanat underground water distribution systems using HEXAGON spy satellite imagery. *Journal of Archaeological Science* 171, 106053. doi:10.1016/j.jas.2024.106053. CC BY 4.0.
YOLOv9 trained on HEXAGON (KH-9) tiles and synthetic data from Maiwand (Afghanistan) and the Gorgan Plain (Iran); tested on HEXAGON in Afghanistan, Iran and **Morocco (Rissani)**, and on CORONA in the Gorgan Plain; the abstract notes that black-and-white CORONA has been limited in CNNs by a high rate of false positives. A deep model has therefore already been applied to Moroccan khettaras; this project does not claim the first automated detection of khettaras.

**Li, Q., Guo, H., Luo, L., Wang, X. (2022).** Automatic mapping of karez in Turpan Basin based on Google Earth images and the YOLOv5 model. *Remote Sensing* 14(14), 3318. doi:10.3390/rs14143318. CC BY 4.0.
YOLOv5 on high-resolution Google Earth images with post-processing; shafts grouped into karez lines by DBSCAN clustering (abstract). Google Earth images are not used here (licence).

**Ilniyaz, O., Zhang, Y., Wang, L., Zhang, X., Kurban, A., Eziz, A., Ablimit, K., Bourgeois, J., Barbaix, S., Van de Voorde, T., Jiang, J., Xiang, X., Wang, Y. (2025).** A detection-screening framework for karez (ancient underground irrigation system) using deep learning and geospatial analysis. *npj Heritage Science* 13, 429. doi:10.1038/s40494-025-01967-6. CC BY-NC-ND 4.0.
Faster R-CNN, SSD, YOLOv3 and MMDetection on high-resolution satellite imagery (MMDetection best, mAP50-95 0.833), then a directed fan-shaped buffer with hierarchical clustering to remove shaft-like false detections; field validation reports 90.20% of false detections removed (abstract).

## Khettaras in south-eastern Morocco

**Lightfoot, D. R. (1996).** Moroccan khettara: traditional irrigation and progressive desiccation. *Geoforum* 27(2), 261–273. doi:10.1016/0016-7185(96)00008-5.

**Hayes-Rich, E., Levy, J., Hayes-Rich, N., Lightfoot, D., Gauthier, Y. (2023).** Searching for hidden waters: the effectiveness of remote sensing in assessing the distribution and status of a traditional, earthen irrigation system (khettara) in Morocco. *Journal of Archaeological Science: Reports* 51, 104175. doi:10.1016/j.jasrep.2023.104175.

**Rayne, L., Brandolini, F., Makovics, J. L., Hayes-Rich, E., Levy, J., Irvine, H., Assi, L., Bokbot, Y. (2023).** Detecting desertification in the ancient oases of southern Morocco. *Scientific Reports* 13, 19424. doi:10.1038/s41598-023-46319-1. CC BY 4.0.
Random-forest land-cover classification (Sentinel-2 composite, tasselled cap, Sentinel-1 VV) at Skoura oasis, 74–76% accuracy for the desertification class (abstract).

**Khardi, Y., Lacombe, G., Kuper, M., Taky, A., Bouarfa, S., Hammani, A. (2023).** Pomper ou disparaître : le dilemme du renforcement des khettaras par le pompage solaire dans les oasis du Maroc. *Cahiers Agricultures* 32, 1. doi:10.1051/cagri/2022030. CC BY-NC 4.0.
Drying khettaras in southern Moroccan oases reinforced by solar-powered wells or boreholes (abstract): a khettara that still flows may no longer be fed by gravity drainage alone.

**Beraaouz, M., Abioui, M., Hssaisoune, M., Martínez-Frías, J. (2022).** Khettaras in the Tafilalet oasis (Morocco): contribution to the promotion of tourism and sustainable development. *Built Heritage* 6, 24. doi:10.1186/s43238-022-00073-x. CC BY 4.0.
Decline attributed to groundwater pumping, droughts and disinterest; restoration of abandoned khettaras in the Tafilalet (2008–2011) for cultural tourism (abstract).

**de Haas, H., El Ghanjou, H. (2000).** *General Introduction to the Todgha Valley: Population, Migration, Agricultural Development.* IMAROM Working Paper Series no. 5, January 2000. University of Amsterdam / Université Mohammed V Rabat; EC DG XII INCO-DC programme, contract IC18-CT97-0134. PDF: https://heindehaas.org/wp-content/uploads/2015/05/de-haas-el-ghanjou-2000-general-introduction-to-the-todgha-valley.pdf
- p. iii: the flow decreases downstream "until the streams get entirely subsurface after Tinghir. In the lower Todgha, therefore, more and more use has to be made of *khettara* techniques in order to tap underground water."
- p. iii, note 2: upper Todgha = communities of Todgha Oulya and Tinghir; lower Todgha = Todgha Soufla and Taghzout n'Aït Atta.
- p. iii–iv: the Ghallil plain stretches "over a length of about ten km on the right bank of the Todgha" after the easternmost point of the old oasis; formerly collective pasture, "farmers are dependent on the use of Diesel engines to pump up the underground water".
- p. 7: the Aït Atta "never gained direct access to the river water. In order to irrigate their fields, they were obliged to dig laborious khettara systems"; "the sources of the various khettaras are often on Ahl Todgha or El Hart territory".
- p. 24: people from the Todgha worked on the khettaras of Marrakech "at least from the Almohad period (1140-1269)" (citing Deverdun 1956:87).
Basis of `todgha_soufla` in `configs/aoi.yaml`. Grey literature (project report).

## Position of this work

Shaft detection with a CNN on declassified imagery is established (Soroush et al. 2020; Buławka et al. 2024, including Rissani, Morocco). This repository adds: an annotated, openly licensed point-and-line dataset for Jorf and the lower Todgha on CORONA 1970 and HEXAGON 1980; a detector evaluated on a held-out spatial band; linking of detected shafts into lines; orientation of the lines from a DEM; and a line-by-line 1970 → 1980 → 2026 comparison.
