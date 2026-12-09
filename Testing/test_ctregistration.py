"""Tests of DICOMSpectReconLib/ctregistration.py (no Slicer): rigid parameters, preview planes, rigid registration of
a NAC SPECT-like image to a moved CT phantom, the registered CT written as DICOM, and the database lists.

Run: python -m pytest Testing/test_ctregistration.py (from the repository root; needs numpy, scipy, SimpleITK,
pydicom)."""

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "DICOMSpectRecon"))

from DICOMSpectReconLib import ctregistration as CR  # noqa: E402
from DICOMSpectReconLib import sitkreg as SR  # noqa: E402


def _ellipsoid(shape, centre, radii):
    k, j, i = np.indices(shape, dtype=float)
    return (((i - centre[0]) / radii[0]) ** 2 + ((j - centre[1]) / radii[1]) ** 2
            + ((k - centre[2]) / radii[2]) ** 2) <= 1.0


def _phantomCt(shape=(60, 96, 96)):
    """Thorax-like CT [k, j, i] in HU: body, two lungs, spine."""
    ct = np.full(shape, -1000.0, dtype=np.float32)
    nk, nj, ni = shape
    ct[_ellipsoid(shape, (ni / 2, nj / 2, nk / 2), (40, 28, 40))] = 40.0
    ct[_ellipsoid(shape, (ni / 2 - 18, nj / 2, nk / 2 + 4), (12, 16, 22))] = -800.0
    ct[_ellipsoid(shape, (ni / 2 + 19, nj / 2 + 2, nk / 2 + 2), (13, 15, 20))] = -800.0
    ct[_ellipsoid(shape, (ni / 2, nj / 2 + 20, nk / 2), (5, 5, 40))] = 700.0
    return ct


def _sitk(array, spacing, origin):
    import SimpleITK as sitk
    image = sitk.GetImageFromArray(array)
    image.SetSpacing(spacing)
    image.SetOrigin(origin)
    return image


def test_rigid_parameters_round_trip():
    centre = np.array([10.0, -20.0, 35.0])
    parameters = np.array([5.0, -7.5, 12.0, 3.0, -4.0, 8.0])
    matrix = CR.rigidMatrix(parameters, centre)
    assert np.allclose(CR.rigidParameters(matrix, centre), parameters, atol=1e-9)
    assert CR.isIdentity(CR.rigidMatrix(np.zeros(6), centre))
    turned = CR.rotatedAbout(np.eye(4), 2, 90.0, centre)
    assert np.allclose(turned @ np.append(centre, 1.0), np.append(centre, 1.0))


def test_preview_plane_samples_world_points():
    spect = _sitk(np.zeros((20, 30, 40), np.float32), (4.0, 4.0, 4.0), (-80.0, -60.0, 0.0))
    ijk = CR.sitkIjkToRas(spect)
    voxels = np.zeros((20, 30, 40), np.float32)
    voxels[10, 15, 5] = 1.0          # i = 5 is on the patient's right (LPS x small = RAS R large)
    grid = CR.PreviewGrid(voxels.shape, ijk, pixels=161)
    point = (ijk @ np.array([5, 15, 10, 1.0]))[:3]
    plane = CR.samplePlane(voxels, ijk, grid.points("axial", point[2]), order=1)
    row, column = np.unravel_index(np.argmax(plane), plane.shape)
    assert column < plane.shape[1] / 2      # patient right on the left of the view
    shifted = CR.samplePlane(voxels, ijk, grid.points("axial", point[2]), matrix=CR.translated(np.eye(4), (0, 0, 8.0)))
    assert shifted.max() < 1e-6              # moved two slices up, out of this plane


def test_registration_recovers_shift_and_writes_dicom():
    import SimpleITK as sitk
    ct = _phantomCt()
    ctImage = _sitk(ct, (4.0, 4.0, 4.0), (-190.0, -190.0, -120.0))
    # NAC SPECT-like image: activity in the lungs and a little in the body, smooth, on its own grid, with the
    # patient shifted (as on another day)
    from scipy import ndimage
    activity = np.where(ct < -500, 0.0, 0.15).astype(np.float32)
    activity[ct == -800.0] = 1.0
    activity[ct == -1000.0] = 0.0
    activity = ndimage.gaussian_filter(activity, 2.0).astype(np.float32)
    truth = CR.rigidMatrix([12.0, -8.0, 15.0, 0.0, 0.0, 4.0],
                           CR.fieldCentre(ct.shape, CR.sitkIjkToRas(ctImage)))
    moved = CR.resampledCt(_sitk(activity, (4.0, 4.0, 4.0), (-190.0, -190.0, -120.0)), truth)
    spect = sitk.Resample(moved, _sitk(np.zeros((50, 90, 90), np.float32), (4.4, 4.4, 4.4),
                                       (-198.0, -198.0, -110.0)), sitk.Transform(), sitk.sitkLinear, 0.0)
    spect = sitk.Maximum(spect, 0.0)   # the air value of resampledCt is not activity
    spectArray = sitk.GetArrayFromImage(spect)
    spectArray[spectArray < 0] = 0
    fixed = SR.ImageInput(spectArray, CR.sitkIjkToRas(spect), SR.KIND_FUNCTIONAL)
    movingImage = SR.ImageInput(ct, CR.sitkIjkToRas(ctImage), SR.KIND_CT)
    result = SR.register(fixed, movingImage, np.eye(4), SR.RIGID, 4.0, "Standard", None, SR.INIT_CURRENT,
                         samplingMode=SR.SAMPLING_PERCENT)
    centre = CR.fieldCentre(ct.shape, CR.sitkIjkToRas(ctImage))
    found = CR.rigidParameters(result["matrix"], centre)
    expected = CR.rigidParameters(truth, centre)
    assert np.allclose(found[:3], expected[:3], atol=3.0), (found, expected)
    assert np.allclose(found[3:], expected[3:], atol=2.0), (found, expected)

    # the registered CT written as DICOM: same grid, moved content, readable as a series
    import pydicom
    from pydicom.dataset import FileMetaDataset
    tmp = tempfile.mkdtemp()
    files = []
    for k in range(ct.shape[0]):
        ds = pydicom.Dataset()
        ds.file_meta = FileMetaDataset()
        ds.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        ds.file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
        ds.file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian
        ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID
        ds.Modality = "CT"
        ds.PatientID = "X"
        ds.SeriesInstanceUID = "1.2.3"
        ds.ImagePositionPatient = [-190.0, -190.0, -120.0 + 4.0 * k]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.PixelSpacing = [4.0, 4.0]
        ds.SliceThickness = 4.0
        ds.Rows, ds.Columns = ct.shape[1], ct.shape[2]
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
        ds.RescaleIntercept, ds.RescaleSlope = -1024, 1
        ds.PixelData = (ct[k] + 1024).astype("<u2").tobytes()
        path = os.path.join(tmp, f"in{k:03d}.dcm")
        ds.save_as(path, enforce_file_format=True)
        files.append(path)
    out = CR.writeRegisteredCt(files, result["matrix"], os.path.join(tmp, "out"), "9.9.9", "CT (registered)",
                               log=lambda text: None)
    assert len(out) == len(files)
    first = pydicom.dcmread(out[0])
    assert first.FrameOfReferenceUID == "9.9.9" and first.SeriesInstanceUID != "1.2.3"
    assert first.SeriesDescription == "CT (registered)" and first.PixelRepresentation == 1
    written = CR.readCtImage(out)
    assert written.GetSize() == ctImage.GetSize()
    assert np.allclose(written.GetOrigin(), CR.movedGridOrigin(ctImage, result["matrix"]), atol=1e-3)
    expectedArray = sitk.GetArrayFromImage(CR.resampledCt(ctImage, result["matrix"]))
    assert np.abs(sitk.GetArrayFromImage(written) - np.round(expectedArray)).max() <= 1.0
    # the moved lungs now lie where the SPECT has its lung activity
    lungsInSpectGrid = sitk.GetArrayFromImage(sitk.Resample(written, spect, sitk.Transform(), sitk.sitkLinear,
                                                            -1000.0)) < -600
    body = sitk.GetArrayFromImage(sitk.Resample(written, spect, sitk.Transform(), sitk.sitkLinear, -1000.0)) > -900
    hot = spectArray > 0.6 * spectArray.max()
    assert (lungsInSpectGrid & hot).sum() > 0.8 * hot.sum()
    assert body.sum() > 0


class FakeDb:
    def __init__(self):
        # P1b: the same patient written differently on another day (another database entry, same patient ID);
        # the database gives study dates as YYYY-MM-DD
        self.p = {"P1": {"PatientsName": "DOE^JANE", "PatientID": "123"},
                  "P1b": {"PatientsName": "DOE JANE", "PatientID": "123"},
                  "P2": {"PatientsName": "ROE^RICHARD", "PatientID": "456"}}
        self.s = {"S1": {"patient": "P1b", "StudyDate": "2026-12-01", "StudyDescription": "PERFUZYON"},
                  "S2": {"patient": "P1", "StudyDate": "2026-12-02", "StudyDescription": "VENTILASYON"},
                  "S3": {"patient": "P1", "StudyDate": "20250101", "StudyDescription": "OLD"}}
        self.series = {"A": ("S1", "CT", "CT AC", ["a1", "a2", "a3"], "F1"),
                       "B": ("S1", "NM", "PERF SPECT", ["b1"], "F1"),
                       "C": ("S2", "NM", "VENT SPECT", ["c1"], "F2"),
                       "D": ("S3", "CT", "CT", ["d1", "d2"], "F3")}
        self.files = {}
        for uid, (study, modality, description, files, frame) in self.series.items():
            for f in files:
                self.files[f] = {"0008,0060": modality, "0020,0052": frame, "0020,000D": study,
                                 "0010,0020": self.p[self.s[study]["patient"]]["PatientID"],
                                 "0008,0020": self.s[study]["StudyDate"].replace("-", "")}

    def patients(self):
        return list(self.p)

    def studiesForPatient(self, uid):
        return [s for s, v in self.s.items() if v["patient"] == uid]

    def seriesForStudy(self, uid):
        return [s for s, v in self.series.items() if v[0] == uid]

    def filesForSeries(self, uid):
        return self.series[uid][3]

    def fieldForPatient(self, field, uid):
        return self.p[uid].get(field, "")

    def fieldForStudy(self, field, uid):
        return self.s[uid].get(field, "")

    def fieldForSeries(self, field, uid):
        return {"Modality": self.series[uid][1], "SeriesDescription": self.series[uid][2]}.get(field, "")

    def fileValue(self, f, tag):
        return self.files.get(f, {}).get(tag, "")

    def patientForStudy(self, uid):
        return self.s[uid]["patient"]


def test_database_lists_and_matching():
    lists = CR.DatabaseLists(FakeDb())
    patients = lists.patients()
    assert [p["uids"] for p in patients] == [["P1", "P1b"], ["P2"]] and patients[0]["label"] == "DOE JANE - 123"
    studies = lists.studies(patients[0]["uids"])
    assert [s["uid"] for s in studies] == ["S2", "S1", "S3"]  # newest first, the studies without a CT too
    assert studies[0]["label"] == "02-12-2026 VENTILASYON  (no CT)"
    assert [s["uid"] for s in lists.studies(patients[0]["uids"], ctOnly=True)] == ["S1", "S3"]
    perfusion = studies[1]
    assert perfusion["series"][0]["label"] == "CT AC - 3 images"
    vent = lists.nmContext("c1")                              # ventilation SPECT without its own CT
    assert vent["patientUID"] == "P1" and vent["studyUID"] == "S2"
    index = CR.defaultStudyIndex(studies, vent)
    assert studies[index]["uid"] == "S1"                      # the perfusion study, one day apart
    match = CR.matchOf(studies[index]["series"][0], studies[index], vent, "123")
    assert match == CR.MATCH_OTHER_STUDY and CR.needsRegistration(match)
    perf = lists.nmContext("b1")
    assert studies[CR.defaultStudyIndex(studies, perf)]["uid"] == "S1"
    assert CR.matchOf(perfusion["series"][0], perfusion, perf, "123") == CR.MATCH_SAME_FRAME
    assert not CR.needsRegistration(CR.MATCH_SAME_FRAME) and not CR.needsRegistration(CR.MATCH_SAME_STUDY)
    assert CR.matchOf(perfusion["series"][0], perfusion, vent, "456") == CR.MATCH_OTHER_PATIENT


def test_large_shift_keeps_the_ct():
    """A CT of another day can be far from the SPECT (other table position): the moved CT must not be cut to its old
    grid, which would leave only air (an empty attenuation map)."""
    import SimpleITK as sitk
    ct = _phantomCt()
    ctImage = _sitk(ct, (4.0, 4.0, 4.0), (-190.0, -190.0, -120.0))
    matrix = CR.translated(np.eye(4), (30.0, -50.0, 600.0))      # 600 mm head-feet: far outside the old grid
    moved = CR.resampledCt(ctImage, matrix)
    assert np.allclose(np.array(moved.GetOrigin()) - np.array(ctImage.GetOrigin()), (-30.0, 50.0, 600.0))
    assert np.allclose(sitk.GetArrayFromImage(moved), ct, atol=1e-3)   # pure shift: same voxels on the moved grid
    rotated = CR.rigidMatrix([0, 0, 600.0, 0, 0, 10.0], CR.fieldCentre(ct.shape, CR.sitkIjkToRas(ctImage)))
    body = sitk.GetArrayFromImage(CR.resampledCt(ctImage, rotated)) > -900
    assert body.sum() > 0.9 * (ct > -900).sum()
