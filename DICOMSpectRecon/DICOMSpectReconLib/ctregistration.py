"""CT from another study for attenuation correction: rigid registration geometry, preview planes, the registered CT
written as a DICOM series, and the patient / study / series lists of the DICOM database (no Slicer scene; numpy,
scipy, SimpleITK and pydicom).

Conventions (as in sitkreg.py): arrays are [k, j, i]; ijkToRas maps (i, j, k, 1) to world RAS in mm. The registration
matrix M maps CT points (native RAS, as the CT files place it) to the SPECT's world RAS. A CT of the SPECT's own study
(same frame of reference, or same study) is used as the scanner placed it: M is the identity and nothing is written.
"""

import datetime
import math
import os
import shutil
import time

import numpy as np

LPS = np.diag([-1.0, -1.0, 1.0, 1.0])   # RAS <-> LPS (its own inverse)
AIR_HU = -1000.0

# Where the CT was found, relative to the SPECT (used as the match text of the reconstruction window)
MATCH_SAME_FRAME = "same frame of reference"
MATCH_SAME_STUDY = "same study"
MATCH_OTHER_STUDY = "other study"
MATCH_OTHER_PATIENT = "other patient"
REGISTERED_PREFIX = "registered to the SPECT"

VIEWS = ("axial", "coronal", "sagittal")
# view -> (row axis, column axis, normal axis) as RAS indices, with the direction of increasing row / column.
# Radiological display, as Slicer: patient right on the left of axial and coronal views (column runs to -R),
# anterior on top of axial views and on the left of sagittal views, superior on top of coronal and sagittal views.
VIEW_AXES = {
    "axial": ((1, -1.0), (0, -1.0), 2),
    "coronal": ((2, -1.0), (0, -1.0), 1),
    "sagittal": ((2, -1.0), (1, -1.0), 0),
}

REGISTERED_FOLDER_DAYS = 7      # registered CT series older than this are removed from the temporary folder


# ---------------------------------------------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------------------------------------------
def sitkIjkToRas(image):
    """4x4 IJK-to-RAS matrix of a SimpleITK image (which is in LPS)."""
    spacing = np.array(image.GetSpacing(), dtype=float)
    direction = np.array(image.GetDirection(), dtype=float).reshape(3, 3)
    matrix = np.eye(4)
    matrix[:3, :3] = direction * spacing
    matrix[:3, 3] = image.GetOrigin()
    return LPS @ matrix


def fieldCentre(shape, ijkToRas):
    """World RAS centre of an image [k, j, i]."""
    k, j, i = (np.asarray(shape, dtype=float) - 1.0) / 2.0
    return (ijkToRas @ np.array([i, j, k, 1.0]))[:3]


def worldCorners(shape, ijkToRas, matrix=None):
    k, j, i = (np.asarray(shape, dtype=float) - 1.0)
    corners = np.array([[a, b, c, 1.0] for a in (0, i) for b in (0, j) for c in (0, k)]).T
    points = ijkToRas @ corners
    if matrix is not None:
        points = matrix @ points
    return points[:3].T


def worldBounds(shape, ijkToRas, matrix=None):
    """(min RAS, max RAS) of the voxel centres."""
    corners = worldCorners(shape, ijkToRas, matrix)
    return corners.min(axis=0), corners.max(axis=0)


def headFeetOverlap(spectShape, spectIjkToRas, ctShape, ctIjkToRas, matrix=None):
    """Fraction of the SPECT's head-feet (S) range that the CT covers with the given matrix."""
    sLow, sHigh = worldBounds(spectShape, spectIjkToRas)
    cLow, cHigh = worldBounds(ctShape, ctIjkToRas, matrix)
    length = max(1e-6, sHigh[2] - sLow[2])
    return float(max(0.0, min(sHigh[2], cHigh[2]) - max(sLow[2], cLow[2])) / length)


def rotationMatrix(anglesDeg):
    """R = Rz(S) . Ry(A) . Rx(R): rotation about the R (left-right), A (front-back) and S (head-feet) axes, degrees."""
    a, b, c = (math.radians(float(v)) for v in anglesDeg)
    rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return rz @ ry @ rx


def eulerAngles(rotation):
    """Angles (degrees, about R, A, S) of rotationMatrix() for a rotation matrix."""
    r = np.asarray(rotation, dtype=float)
    b = math.asin(float(np.clip(-r[2, 0], -1.0, 1.0)))
    if abs(math.cos(b)) > 1e-6:
        a = math.atan2(r[2, 1], r[2, 2])
        c = math.atan2(r[1, 0], r[0, 0])
    else:   # gimbal lock: put everything in the first angle
        a = math.atan2(-r[1, 2], r[1, 1])
        c = 0.0
    return np.degrees([a, b, c])


def nearestRotation(matrix3):
    u, _, vt = np.linalg.svd(np.asarray(matrix3, dtype=float))
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    return rotation


def rigidMatrix(parameters, centre):
    """4x4 matrix from (shift R, A, S in mm, rotation about R, A, S in degrees); the rotation turns about centre
    (world RAS, e.g. the centre of the SPECT field)."""
    shift = np.asarray(parameters[:3], dtype=float)
    rotation = rotationMatrix(parameters[3:6])
    centre = np.asarray(centre, dtype=float)
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = shift + centre - rotation @ centre
    return matrix


def rigidParameters(matrix, centre):
    """Inverse of rigidMatrix(): (shift R, A, S mm, rotation about R, A, S degrees) of a rigid matrix."""
    matrix = np.asarray(matrix, dtype=float)
    rotation = nearestRotation(matrix[:3, :3])
    centre = np.asarray(centre, dtype=float)
    shift = matrix[:3, 3] - centre + rotation @ centre
    return np.concatenate([shift, eulerAngles(rotation)])


def translated(matrix, deltaRas):
    out = np.array(matrix, dtype=float)
    out[:3, 3] += np.asarray(deltaRas, dtype=float)
    return out


def rotatedAbout(matrix, axis, degrees, pivot):
    """matrix followed by a rotation of degrees about the RAS axis (0, 1, 2) through pivot (world RAS)."""
    angles = [0.0, 0.0, 0.0]
    angles[axis] = degrees
    turn = rigidMatrix([0.0, 0.0, 0.0] + angles, pivot)
    return turn @ np.asarray(matrix, dtype=float)


def centredMatrix(matrix, ctShape, ctIjkToRas, spectShape, spectIjkToRas):
    """matrix with the CT's centre moved onto the centre of the SPECT field (rotation kept)."""
    ctCentre = (np.asarray(matrix, dtype=float) @ np.append(fieldCentre(ctShape, ctIjkToRas), 1.0))[:3]
    return translated(matrix, fieldCentre(spectShape, spectIjkToRas) - ctCentre)


def isIdentity(matrix, tolerance=1e-6):
    return matrix is None or np.allclose(np.asarray(matrix, dtype=float), np.eye(4), atol=tolerance)


def describeMatrix(matrix, centre):
    p = rigidParameters(matrix, centre)
    return (f"shift R {p[0]:+.1f}, A {p[1]:+.1f}, S {p[2]:+.1f} mm; "
            f"rotation about R {p[3]:+.1f}, A {p[4]:+.1f}, S {p[5]:+.1f} deg")


# ---------------------------------------------------------------------------------------------------------------
# Preview planes
# ---------------------------------------------------------------------------------------------------------------
class PreviewGrid:
    """Square preview planes through the SPECT field: pixels pixel mm apart, centred on the field in the plane, at
    the slice position given in world RAS."""

    def __init__(self, spectShape, spectIjkToRas, pixels=256):
        self.low, self.high = worldBounds(spectShape, spectIjkToRas)
        self.centre = (self.low + self.high) / 2.0
        self.pixels = int(pixels)
        extent = float(np.max(self.high - self.low))
        self.pixelMm = max(extent, 1.0) / max(1, self.pixels - 1)

    def sliceRange(self, view):
        normal = VIEW_AXES[view][2]
        return float(self.low[normal]), float(self.high[normal])

    def points(self, view, position):
        """World RAS of every pixel [rows, columns, 3] of the view at the slice position (mm along its normal)."""
        (rowAxis, rowSign), (colAxis, colSign), normal = VIEW_AXES[view]
        n = self.pixels
        offsets = (np.arange(n) - (n - 1) / 2.0) * self.pixelMm
        points = np.empty((n, n, 3))
        points[...] = self.centre
        points[..., rowAxis] = self.centre[rowAxis] + rowSign * offsets[:, None]
        points[..., colAxis] = self.centre[colAxis] + colSign * offsets[None, :]
        points[..., normal] = position
        return points

    def screenToWorldDelta(self, view, dxPixels, dyPixels, displayScale=1.0):
        """World RAS shift of a mouse drag (pixels on the shown view, displayScale view pixels per grid pixel)."""
        (rowAxis, rowSign), (colAxis, colSign), _ = VIEW_AXES[view]
        delta = np.zeros(3)
        mm = self.pixelMm / max(displayScale, 1e-6)
        delta[colAxis] += colSign * dxPixels * mm
        delta[rowAxis] += rowSign * dyPixels * mm
        return delta


def samplePlane(voxels, ijkToRas, pointsRas, matrix=None, order=1, fill=0.0):
    """Values of an image [k, j, i] at world RAS points [..., 3]. matrix (image native -> world) moves the image."""
    from scipy import ndimage
    toNative = np.linalg.inv(ijkToRas) if matrix is None else np.linalg.inv(np.asarray(matrix) @ ijkToRas)
    shape = pointsRas.shape[:-1]
    flat = pointsRas.reshape(-1, 3)
    ijk = (toNative[:3, :3] @ flat.T) + toNative[:3, 3:4]
    coordinates = np.stack([ijk[2], ijk[1], ijk[0]])   # k, j, i
    values = ndimage.map_coordinates(voxels, coordinates, order=order, mode="constant", cval=fill, prefilter=False)
    return values.reshape(shape)


# ---------------------------------------------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------------------------------------------
def readCtImage(files, previewSpacingMm=None):
    """CT (SimpleITK, float32 HU) from sorted files; with previewSpacingMm, block-averaged in plane to about that
    pixel size (registration and preview do not need sub-millimetre pixels)."""
    import SimpleITK as sitk
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(list(files))
    image = sitk.Cast(reader.Execute(), sitk.sitkFloat32)
    if previewSpacingMm:
        spacing = image.GetSpacing()
        factors = [max(1, int(previewSpacingMm // s)) if s > 0 else 1 for s in spacing[:2]] + [1]
        if any(f > 1 for f in factors):
            image = sitk.BinShrink(image, factors)
    return image


def movedGridOrigin(ctImage, matrix):
    """Origin (LPS) of the CT's grid (same size, spacing and direction) moved with the CT: its centre goes where
    matrix puts the CT's centre. A CT from another day can be hundreds of millimetres away from the SPECT, so the
    moved CT is not resampled on its old grid, which it would leave."""
    size = np.array(ctImage.GetSize(), dtype=float)
    centreIndex = (size - 1.0) / 2.0
    centreLps = np.array(ctImage.TransformContinuousIndexToPhysicalPoint(tuple(float(v) for v in centreIndex)))
    centreRas = (LPS[:3, :3] @ centreLps)
    movedRas = (np.asarray(matrix, dtype=float) @ np.append(centreRas, 1.0))[:3]
    return np.array(ctImage.GetOrigin()) + (LPS[:3, :3] @ movedRas - centreLps)


def resampledCt(ctImage, matrix, pixelType=None):
    """The CT moved by matrix (CT native -> world RAS), resampled on its grid moved with it (movedGridOrigin; same
    size, spacing and direction; air outside)."""
    import SimpleITK as sitk
    inverse = LPS @ np.linalg.inv(np.asarray(matrix, dtype=float)) @ LPS   # output (world) point -> CT point, LPS
    transform = sitk.AffineTransform(3)
    transform.SetMatrix(tuple(float(v) for v in inverse[:3, :3].ravel()))
    transform.SetTranslation(tuple(float(v) for v in inverse[:3, 3]))
    out = sitk.Resample(ctImage, ctImage.GetSize(), transform, sitk.sitkLinear,
                        tuple(float(v) for v in movedGridOrigin(ctImage, matrix)), ctImage.GetSpacing(),
                        ctImage.GetDirection(), AIR_HU, sitk.sitkFloat32)
    if pixelType is not None:
        out = sitk.Cast(sitk.Clamp(sitk.Round(out), sitk.sitkFloat32, -32768, 32767), pixelType)
    return out


def _newUid():
    import pydicom
    return pydicom.uid.generate_uid()


def writeRegisteredCt(files, matrix, outDir, frameOfReferenceUID="", description="", note="", log=print):
    """The CT series (files, sorted along the slice normal) moved by matrix and written as a new DICOM series in
    outDir (its grid moved with it, new series / instance UIDs, frame of reference of the SPECT). Returns the written
    files."""
    import pydicom
    import SimpleITK as sitk
    from .nmdata import saveExplicitLittleEndian

    image = readCtImage(files)
    moved = resampledCt(image, matrix, sitk.sitkInt16)
    voxels = sitk.GetArrayFromImage(moved)      # [k, j, i]
    origin = np.array(moved.GetOrigin())
    direction = np.array(moved.GetDirection()).reshape(3, 3)
    spacing = np.array(moved.GetSpacing())
    os.makedirs(outDir, exist_ok=True)
    seriesUID = _newUid()
    written = []
    for k in range(voxels.shape[0]):
        # the slice's own header (the resampled image keeps the grid of the sorted files), without its pixels
        ds = pydicom.dcmread(files[min(k, len(files) - 1)], stop_before_pixels=True)
        position = origin + direction[:, 2] * spacing[2] * k
        ds.ImagePositionPatient = [f"{v:.4f}" for v in position]
        ds.ImageOrientationPatient = [f"{v:.6f}" for v in (*direction[:, 0], *direction[:, 1])]
        ds.PixelSpacing = [f"{spacing[1]:.6f}", f"{spacing[0]:.6f}"]
        ds.SliceThickness = f"{spacing[2]:.4f}"
        if "SliceLocation" in ds:
            ds.SliceLocation = f"{position[2]:.4f}"
        ds.Rows, ds.Columns = int(voxels.shape[1]), int(voxels.shape[2])
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.RescaleSlope, ds.RescaleIntercept = "1", "0"
        for key in ("PixelPaddingValue", "PixelPaddingRangeLimit", "SmallestImagePixelValue",
                    "LargestImagePixelValue", "LossyImageCompression"):
            if key in ds:
                delattr(ds, key)
        for key in ("PixelData", "FloatPixelData", "DoubleFloatPixelData"):
            if key in ds:
                delattr(ds, key)
        ds.PixelData = np.ascontiguousarray(voxels[k], dtype="<i2").tobytes()
        ds["PixelData"].VR = "OW"
        ds.SeriesInstanceUID = seriesUID
        ds.SOPInstanceUID = _newUid()
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID
        ds.InstanceNumber = k + 1
        if frameOfReferenceUID:
            ds.FrameOfReferenceUID = frameOfReferenceUID
        imageType = [str(v) for v in (getattr(ds, "ImageType", []) or ["ORIGINAL", "PRIMARY", "AXIAL"])]
        ds.ImageType = ["DERIVED", "SECONDARY"] + imageType[2:]
        if description:
            ds.SeriesDescription = description[:64]
        if note:
            ds.DerivationDescription = note[:1024]
        path = os.path.join(outDir, f"CT{k + 1:05d}.dcm")
        saveExplicitLittleEndian(ds, path)
        written.append(path)
    log(f"Registered CT written: {len(written)} slices in {outDir}")
    return written


def registeredCtFolder(root, seriesUID):
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    safe = "".join(c for c in (seriesUID or "ct") if c.isalnum() or c == ".")[-40:]
    return os.path.join(root, f"{stamp}-{safe}")


def removeOldFolders(root, days=REGISTERED_FOLDER_DAYS):
    """Remove registered CT series older than days from root (they are only needed while the SPECT is loaded)."""
    if not os.path.isdir(root):
        return
    limit = time.time() - days * 86400
    for name in os.listdir(root):
        path = os.path.join(root, name)
        try:
            if os.path.isdir(path) and os.path.getmtime(path) < limit:
                shutil.rmtree(path, ignore_errors=True)
        except OSError:
            pass


# ---------------------------------------------------------------------------------------------------------------
# DICOM database lists (slicer.dicomDatabase or any object with the same methods)
# ---------------------------------------------------------------------------------------------------------------
TAG_PATIENT_ID = "0010,0020"
TAG_PATIENT_NAME = "0010,0010"
TAG_STUDY_UID = "0020,000D"
TAG_STUDY_DATE = "0008,0020"
TAG_STUDY_DESCRIPTION = "0008,1030"
TAG_SERIES_UID = "0020,000E"
TAG_SERIES_DESCRIPTION = "0008,103E"
TAG_SERIES_NUMBER = "0020,0011"
TAG_MODALITY = "0008,0060"
TAG_FRAME_OF_REFERENCE = "0020,0052"


def _text(value):
    return str(value or "").strip()


def dicomDate(value):
    """YYYYMMDD from a DICOM date or the database's YYYY-MM-DD; "" if it is neither."""
    digits = "".join(c for c in _text(value) if c.isdigit())
    return digits[:8] if len(digits) >= 8 else ""


def formatDate(value):
    """DICOM date YYYYMMDD (or YYYY-MM-DD) -> DD-MM-YYYY (as in Castor); anything else unchanged."""
    value = dicomDate(value) or _text(value)
    if len(value) == 8 and value.isdigit():
        return f"{value[6:8]}-{value[4:6]}-{value[0:4]}"
    return value


def patientName(value):
    return _text(value).replace("^", " ").strip()


class DatabaseLists:
    """Patients, studies and CT series of a DICOM database, for the drop-down lists."""

    def __init__(self, db):
        self.db = db

    def _field(self, kind, field, uid, files=None, tag=None):
        value = ""
        try:
            value = getattr(self.db, f"fieldFor{kind}")(field, uid)
        except Exception:
            value = ""
        if not _text(value) and files and tag:
            try:
                value = self.db.fileValue(files[0], tag)
            except Exception:
                value = ""
        return _text(value)

    def patients(self):
        """[{"uids", "uid", "id", "name", "label"}] sorted by name. The database keeps a patient once per patient
        ID + name + birth date, so one patient whose name was written differently on another day (another camera
        or CT) has several entries: entries with the same patient ID are merged (uids)."""
        byId, out = {}, []
        for uid in list(self.db.patients()):
            name = patientName(self._field("Patient", "PatientsName", uid))
            pid = self._field("Patient", "PatientID", uid)
            if pid and pid in byId:
                byId[pid]["uids"].append(uid)
                continue
            label = f"{name or '(no name)'} - {pid}" if pid else (name or "(no name)")
            entry = {"uids": [uid], "uid": uid, "id": pid, "name": name, "label": label}
            if pid:
                byId[pid] = entry
            out.append(entry)
        out.sort(key=lambda p: (p["name"].lower(), p["id"]))
        return out

    def ctSeries(self, studyUID):
        """[{"uid", "files", "description", "number", "frame", "label"}] of the CT series of a study, the largest
        first."""
        out = []
        for seriesUID in list(self.db.seriesForStudy(studyUID)):
            files = list(self.db.filesForSeries(seriesUID))
            if not files:
                continue
            modality = self._field("Series", "Modality", seriesUID, files, TAG_MODALITY).upper()
            if modality != "CT":
                continue
            description = self._field("Series", "SeriesDescription", seriesUID, files, TAG_SERIES_DESCRIPTION)
            number = self._field("Series", "SeriesNumber", seriesUID, files, TAG_SERIES_NUMBER)
            try:
                frame = _text(self.db.fileValue(files[0], TAG_FRAME_OF_REFERENCE))
            except Exception:
                frame = ""
            label = f"{('#' + number + ' ') if number else ''}{description or 'CT'} - {len(files)} images"
            out.append({"uid": seriesUID, "files": files, "description": description or "CT", "number": number,
                        "frame": frame, "label": label})
        out.sort(key=lambda s: -len(s["files"]))
        return out

    def studies(self, patientUIDs, ctOnly=False):
        """[{"uid", "date", "description", "series", "label"}] of a patient (one database entry or a list of
        them), newest first; series = the study's CT series. With ctOnly only the studies that hold a CT series;
        otherwise the others are listed too, marked "(no CT)"."""
        if isinstance(patientUIDs, str):
            patientUIDs = [patientUIDs]
        out, seen = [], set()
        for patientUID in patientUIDs:
            for studyUID in list(self.db.studiesForPatient(patientUID)):
                if studyUID in seen:
                    continue
                seen.add(studyUID)
                series = self.ctSeries(studyUID)
                if ctOnly and not series:
                    continue
                date = dicomDate(self._field("Study", "StudyDate", studyUID))
                description = self._field("Study", "StudyDescription", studyUID)
                label = f"{formatDate(date) or '(no date)'} {description or ''}".strip()
                if not series:
                    label += "  (no CT)"
                out.append({"uid": studyUID, "date": date, "description": description, "series": series,
                            "label": label})
        out.sort(key=lambda s: s["date"], reverse=True)
        return out

    def nmContext(self, nmFile):
        """{"patientUID", "patientID", "studyUID", "studyDate", "frame"} of the SPECT projection file."""
        db = self.db
        context = {"patientUID": "", "patientID": "", "studyUID": "", "studyDate": "", "frame": ""}
        try:
            context["patientID"] = _text(db.fileValue(nmFile, TAG_PATIENT_ID))
            context["studyUID"] = _text(db.fileValue(nmFile, TAG_STUDY_UID))
            context["studyDate"] = dicomDate(db.fileValue(nmFile, TAG_STUDY_DATE))
            context["frame"] = _text(db.fileValue(nmFile, TAG_FRAME_OF_REFERENCE))
        except Exception:
            pass
        if context["studyUID"]:
            try:
                context["patientUID"] = _text(db.patientForStudy(context["studyUID"]))
            except Exception:
                context["patientUID"] = ""
        if not context["patientUID"] and context["patientID"]:
            for uid in list(db.patients()):
                if self._field("Patient", "PatientID", uid) == context["patientID"]:
                    context["patientUID"] = uid
                    break
        return context


def matchOf(series, study, nmContext, patientID=""):
    """How a CT series relates to the SPECT: MATCH_SAME_FRAME / MATCH_SAME_STUDY need no registration."""
    if nmContext.get("patientID") and patientID and patientID != nmContext["patientID"]:
        return MATCH_OTHER_PATIENT
    if nmContext.get("frame") and series.get("frame") == nmContext["frame"]:
        return MATCH_SAME_FRAME
    if nmContext.get("studyUID") and study.get("uid") == nmContext["studyUID"]:
        return MATCH_SAME_STUDY
    return MATCH_OTHER_STUDY


def needsRegistration(match):
    return match not in (MATCH_SAME_FRAME, MATCH_SAME_STUDY)


def defaultStudyIndex(studies, nmContext):
    """Index of the study to offer first: the SPECT's own study when it has a CT, else the study with a CT closest
    in date; 0 when no study has a CT."""
    if not studies:
        return -1
    for index, study in enumerate(studies):
        if study["uid"] == nmContext.get("studyUID") and study.get("series"):
            return index
    withCt = [index for index, study in enumerate(studies) if study.get("series")]
    if not withCt:
        return 0

    def days(date):
        try:
            return datetime.date(int(date[0:4]), int(date[4:6]), int(date[6:8]))
        except (TypeError, ValueError):
            return None

    reference = days(dicomDate(nmContext.get("studyDate", "")))
    if reference is None:
        return withCt[0]
    distances = []
    for index in withCt:
        day = days(dicomDate(studies[index]["date"]))
        distances.append((abs((day - reference).days) if day else 10 ** 6, index))
    return min(distances)[1]
