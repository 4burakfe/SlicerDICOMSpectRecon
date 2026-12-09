"""Helper package of the DICOMSpectRecon and SPECTCalibration modules.

    nmdata          NM header, energy windows, gating, CT cleanup, acquisition metadata (numpy/pydicom only)
    reconstruction  PyTomography OSEM, count scaling, post-filters (no Slicer)
    quantification  calibration factors (cps/MBq), Bq/ml, SUV, calibration library JSON (no Slicer)
    display         numpy -> in-memory preview images
    sitkreg         multi-resolution rigid registration engine (copy of EasyReg's, no Slicer)
    ctregistration  CT of another study: rigid geometry, preview planes, registered CT as DICOM, database lists
    ctregdialog     window: CT from the DICOM database, registration to the SPECT, manual correction
    dialog          the preview/settings window
"""
