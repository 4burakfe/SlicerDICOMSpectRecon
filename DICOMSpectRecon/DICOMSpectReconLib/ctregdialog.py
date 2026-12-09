"""CT from the DICOM database for attenuation correction, with rigid registration to the SPECT.

Opened from the Attenuation correction box of the reconstruction window. The patient, study and CT series are picked
from drop-down lists filled from Slicer's DICOM database (the same database Castor uses while it is active), so a CT
of another study can be used, e.g. the perfusion study's CT for a ventilation SPECT acquired without one. The CT is
shown on a non-attenuation-corrected reconstruction of the SPECT in three planes. A CT of the SPECT's own study (same
frame of reference or same study) is used as the scanner placed it: nothing is registered automatically. A CT of
another study is registered automatically (rigid, the multi-resolution engine of EasyReg, sitkreg.py) and can be
corrected by hand: drag in the views or type the shifts and rotations; Revert changes and Center volume as in EasyReg.
The moved CT is written as a new DICOM series (temporary folder) that the reconstruction uses like any CT.
"""

import logging
import os
import time
import traceback

import numpy as np
import qt
import slicer

from . import ctregistration as CR
from . import display
from . import sitkreg as SR
from .nmdata import cleanCtFiles

VIEW_SIZE = 300
PREVIEW_PIXELS = 256
PREVIEW_CT_SPACING_MM = 2.0      # the CT is block-averaged to about this pixel size for the preview and registration
FINAL_SPACING_MM = 4.0           # last level of the registration (SPECT voxels are about 4-5 mm)
DRAG_DEGREES_PER_PIXEL = 0.25
PROGRESS_INTERVAL_S = 0.1

START_CURRENT = "Current position"
START_CENTRES = "Align centres"
START_SEARCH = "Search head-feet position"
STARTS = {START_CURRENT: SR.INIT_CURRENT, START_CENTRES: SR.INIT_CENTRES, START_SEARCH: SR.INIT_SEARCH}
QUALITIES = ("Fast", "Standard", "Thorough")
CT_WINDOWS = {"Lung": (-500.0, 1400.0), "Soft tissue": (40.0, 400.0), "Bone": (400.0, 1800.0)}
# rotation about a view's normal for a drag to the right: +1 or -1, so that it turns clockwise on the screen
ROTATION_SIGN = {"axial": 1.0, "coronal": -1.0, "sagittal": 1.0}
REGISTER_BUTTON_STYLE = ("QPushButton { background-color: #16a34a; color: white; font-weight: bold; padding: 4px 10px; }"
                         "QPushButton:disabled { background-color: #7fae8f; color: #eeeeee; }")
MATCH_TEXT = {CR.MATCH_SAME_FRAME: "same frame of reference as the SPECT - used as the scanner aligned it, "
                                   "no registration needed",
              CR.MATCH_SAME_STUDY: "same study as the SPECT - used as it is, no automatic registration",
              CR.MATCH_OTHER_STUDY: "other study - registered to the SPECT automatically",
              CR.MATCH_OTHER_PATIENT: "OTHER PATIENT than the SPECT - check the selection"}


class _ViewMouseFilter(qt.QObject):
    """Mouse over a view: left drag moves the CT, right drag rotates it, the wheel changes the slice."""

    def __init__(self, view, owner):
        super().__init__()
        self.view, self.owner = view, owner
        self.last = None
        self.button = None

    @staticmethod
    def _xy(event):
        try:
            point = event.position()
            return point.x(), point.y()
        except AttributeError:
            return event.pos().x(), event.pos().y()

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind == qt.QEvent.Wheel:
            try:
                delta = event.angleDelta().y()
            except AttributeError:
                delta = event.delta()
            if delta:
                self.owner.stepSlice(self.view, 1 if delta > 0 else -1)
            return True
        if kind == qt.QEvent.MouseButtonPress and event.button() in (qt.Qt.LeftButton, qt.Qt.RightButton):
            self.last = self._xy(event)
            self.button = event.button()
            self.owner.beginDrag()
            return True
        if kind == qt.QEvent.MouseMove and self.last is not None:
            x, y = self._xy(event)
            dx, dy = x - self.last[0], y - self.last[1]
            self.last = (x, y)
            if self.button == qt.Qt.LeftButton:
                self.owner.dragMove(self.view, dx, dy)
            else:
                self.owner.dragRotate(self.view, dx)
            return True
        if kind == qt.QEvent.MouseButtonRelease and self.last is not None:
            self.last = None
            self.button = None
            return True
        if kind == qt.QEvent.ContextMenu:
            return True
        return False


class _RunningGuard(qt.QObject):
    """While the registration runs, Escape and the window's close button stop it instead of closing the window."""

    def __init__(self, isRunning, stop):
        super().__init__()
        self.isRunning, self.stop = isRunning, stop

    def eventFilter(self, obj, event):
        if not self.isRunning():
            return False
        if event.type() == qt.QEvent.Close:
            event.ignore()
            self.stop()
            return True
        if event.type() == qt.QEvent.KeyPress and event.key() == qt.Qt.Key_Escape:
            self.stop()
            return True
        return False


class CtRegistrationWindow:
    """Modal window. exec() returns a dict for the reconstruction window or None:
    {"files", "match", "label", "matrix" (None: CT used as it is), "seriesUID", "description", "details"}."""

    def __init__(self, parent, nmFile, nacImage, previous=None, log=print):
        """nacImage: non-attenuation-corrected SPECT (SimpleITK). previous: {"seriesUID", "matrices": {series UID:
        matrix}} of earlier uses of this window for the same SPECT."""
        import SimpleITK as sitk
        self.log = log
        self.nmFile = nmFile
        self.previous = previous or {}
        self.nacArray = np.clip(sitk.GetArrayFromImage(nacImage).astype(np.float32), 0, None)
        self.nacIjkToRas = CR.sitkIjkToRas(nacImage)
        self.nacMax = display.displayReference(self.nacArray)
        self.grid = CR.PreviewGrid(self.nacArray.shape, self.nacIjkToRas, PREVIEW_PIXELS)
        self.rotationCentre = CR.fieldCentre(self.nacArray.shape, self.nacIjkToRas)
        self.slicePositions = {view: float(self.grid.centre[CR.VIEW_AXES[view][2]]) for view in CR.VIEWS}
        self.lists = CR.DatabaseLists(slicer.dicomDatabase)
        self.context = self.lists.nmContext(nmFile)
        self.patients, self.studies, self.series = [], [], []
        self.ct = None              # {"files", "image", "array", "ijkToRas", "series", "study", "match"}
        self.matrix = np.eye(4)
        self.openMatrix = np.eye(4)   # position when the CT was chosen: Revert changes goes back to it
        self.matrices = dict(self.previous.get("matrices", {}))
        self.registration = None    # summary of the last automatic registration of this CT
        self.running = False
        self.cancelRequested = False
        self.result = None
        self.filters = []
        self.renderer = display.PixmapRenderer(VIEW_SIZE)
        self.petColors = display.petColorTable()
        self._build(parent)

    # ---------------- UI ----------------
    def _build(self, parent):
        self.dialog = qt.QDialog(parent)
        self.dialog.setWindowTitle("CT from the DICOM database - registration to the SPECT")
        self.dialog.setModal(True)
        self.guard = _RunningGuard(lambda: self.running, self.onStop)
        self.dialog.installEventFilter(self.guard)
        layout = qt.QHBoxLayout(self.dialog)

        left = qt.QVBoxLayout()
        layout.addLayout(left, 1)
        views = qt.QGridLayout()
        left.addLayout(views)
        self.views, self.sliders, self.infos = {}, {}, {}
        for column, view in enumerate(CR.VIEWS):
            header = qt.QLabel(f"<b>{view.capitalize()}</b>")
            header.setAlignment(qt.Qt.AlignCenter)
            views.addWidget(header, 0, column)
            label = qt.QLabel()
            label.setFixedSize(VIEW_SIZE, VIEW_SIZE)
            label.setAlignment(qt.Qt.AlignCenter)
            label.setStyleSheet("background-color: black; color: gray;")
            label.setContextMenuPolicy(qt.Qt.PreventContextMenu)
            mouse = _ViewMouseFilter(view, self)
            label.installEventFilter(mouse)
            self.filters.append(mouse)
            views.addWidget(label, 1, column)
            low, high = self.grid.sliceRange(view)
            slider = qt.QSlider(qt.Qt.Horizontal)
            slider.setRange(int(np.floor(low)), int(np.ceil(high)))
            slider.setValue(int(round(self.slicePositions[view])))
            slider.connect("valueChanged(int)", lambda value, v=view: self._onSlice(v, value))
            views.addWidget(slider, 2, column)
            info = qt.QLabel("")
            info.setAlignment(qt.Qt.AlignCenter)
            views.addWidget(info, 3, column)
            self.views[view], self.sliders[view], self.infos[view] = label, slider, info

        displayRow = qt.QHBoxLayout()
        displayRow.addWidget(qt.QLabel("SPECT opacity:"))
        self.opacitySlider = qt.QSlider(qt.Qt.Horizontal)
        self.opacitySlider.setRange(0, 100)
        self.opacitySlider.setValue(60)
        self.opacitySlider.connect("valueChanged(int)", lambda value: self.render())
        displayRow.addWidget(self.opacitySlider, 1)
        displayRow.addWidget(qt.QLabel("SPECT window:"))
        self.windowSlider = qt.QSlider(qt.Qt.Horizontal)
        self.windowSlider.setRange(10, 150)
        self.windowSlider.setValue(100)
        self.windowSlider.setToolTip("Upper end of the SPECT colour scale, % of its display maximum")
        self.windowSlider.connect("valueChanged(int)", lambda value: self.render())
        displayRow.addWidget(self.windowSlider, 1)
        displayRow.addWidget(qt.QLabel("CT window:"))
        self.ctWindowCombo = qt.QComboBox()
        self.ctWindowCombo.addItems(list(CT_WINDOWS))
        self.ctWindowCombo.connect("currentIndexChanged(int)", lambda index: self.render())
        displayRow.addWidget(self.ctWindowCombo)
        left.addLayout(displayRow)
        hint = qt.QLabel("<i>Left mouse button: drag to move the CT. Right mouse button: drag left/right to rotate "
                         "it in that view. Mouse wheel: slice. The SPECT is a quick reconstruction without "
                         "attenuation correction, used only here.</i>")
        hint.setWordWrap(True)
        left.addWidget(hint)
        self.logBox = qt.QPlainTextEdit()
        self.logBox.setReadOnly(True)
        self.logBox.setMaximumHeight(110)
        left.addWidget(self.logBox)

        side = qt.QVBoxLayout()
        sideWidget = qt.QWidget()
        sideWidget.setFixedWidth(400)
        sideWidget.setLayout(side)
        layout.addWidget(sideWidget, 0)

        seriesBox = qt.QGroupBox("CT series")
        form = qt.QFormLayout(seriesBox)
        self.patientCombo = qt.QComboBox()
        self.patientCombo.setMaxVisibleItems(25)
        self.patientCombo.setEditable(True)            # type to find a patient
        self.patientCombo.setInsertPolicy(qt.QComboBox.NoInsert)
        self.studyCombo = qt.QComboBox()
        self.seriesCombo = qt.QComboBox()
        form.addRow("Patient:", self.patientCombo)
        form.addRow("Study:", self.studyCombo)
        form.addRow("Series:", self.seriesCombo)
        self.matchLabel = qt.QLabel("")
        self.matchLabel.setWordWrap(True)
        form.addRow(self.matchLabel)
        side.addWidget(seriesBox)

        regBox = qt.QGroupBox("Automatic registration (rigid)")
        regForm = qt.QFormLayout(regBox)
        self.startCombo = qt.QComboBox()
        self.startCombo.addItems(list(STARTS))
        self.startCombo.setToolTip("Where the registration starts: the CT where it is now, the centres of the two "
                                   "images on top of each other, or a search of the head-feet position (scans of "
                                   "different length or table position)")
        self.qualityCombo = qt.QComboBox()
        self.qualityCombo.addItems(list(QUALITIES))
        self.qualityCombo.setCurrentIndex(1)
        regForm.addRow("Start:", self.startCombo)
        regForm.addRow("Quality:", self.qualityCombo)
        buttons = qt.QHBoxLayout()
        self.registerButton = qt.QPushButton("Register")
        self.registerButton.setStyleSheet(REGISTER_BUTTON_STYLE)
        self.registerButton.setToolTip("Rigid registration of the CT to the SPECT (mutual information, coarse to fine "
                                       "down to 4 mm, as EasyReg's multi-resolution engine)")
        self.registerButton.connect("clicked()", self.onRegister)
        self.stopButton = qt.QPushButton("Stop")
        self.stopButton.setEnabled(False)
        self.stopButton.connect("clicked()", self.onStop)
        buttons.addWidget(self.registerButton, 1)
        buttons.addWidget(self.stopButton)
        regForm.addRow(buttons)
        self.progressLabel = qt.QLabel("")
        self.progressLabel.setWordWrap(True)
        regForm.addRow(self.progressLabel)
        side.addWidget(regBox)

        manualBox = qt.QGroupBox("Manual adjustment")
        manual = qt.QGridLayout(manualBox)
        shifts, angles = [], []
        for row, (axis, title) in enumerate((("R", "left-right"), ("A", "front-back"), ("S", "head-feet"))):
            manual.addWidget(qt.QLabel(f"{axis} ({title}):"), row, 0)
            shift = qt.QDoubleSpinBox()
            shift.setRange(-2000.0, 2000.0)
            shift.setDecimals(1)
            shift.setSingleStep(1.0)
            shift.setSuffix(" mm")
            shift.setToolTip(f"Shift of the CT along {axis}")
            angle = qt.QDoubleSpinBox()
            angle.setRange(-180.0, 180.0)
            angle.setDecimals(1)
            angle.setSingleStep(0.5)
            angle.setSuffix(" °")
            angle.setToolTip(f"Rotation of the CT about the {axis} axis through the centre of the SPECT field")
            manual.addWidget(shift, row, 1)
            manual.addWidget(angle, row, 2)
            shifts.append(shift)
            angles.append(angle)
        self.spins = shifts + angles      # the order of CR.rigidParameters()
        for spin in self.spins:
            spin.connect("valueChanged(double)", self._onSpinChanged)
        manual.addWidget(qt.QLabel("<i>shift</i>"), 3, 1, qt.Qt.AlignCenter)
        manual.addWidget(qt.QLabel("<i>rotation</i>"), 3, 2, qt.Qt.AlignCenter)
        buttonRow = qt.QHBoxLayout()
        self.centreButton = qt.QPushButton("Center volume")
        self.centreButton.setToolTip("Move the CT so that its centre is on the centre of the SPECT field "
                                     "(rotation kept)")
        self.centreButton.connect("clicked()", self.onCentre)
        self.revertButton = qt.QPushButton("Revert changes")
        self.revertButton.setToolTip("Back to the position the CT had when it was chosen (the scanner's position, "
                                     "or the registration accepted earlier for this SPECT)")
        self.revertButton.connect("clicked()", self.onRevert)
        buttonRow.addWidget(self.centreButton)
        buttonRow.addWidget(self.revertButton)
        manual.addLayout(buttonRow, 4, 0, 1, 3)
        side.addWidget(manualBox)

        self.statusLabel = qt.QLabel("")
        self.statusLabel.setWordWrap(True)
        side.addWidget(self.statusLabel)
        side.addStretch(1)

        actions = qt.QHBoxLayout()
        self.okButton = qt.QPushButton("Use this CT")
        self.okButton.setToolTip("Use the CT, as placed here, for attenuation correction (and the CT views)")
        self.okButton.setDefault(True)
        self.okButton.connect("clicked()", self.onAccept)
        cancel = qt.QPushButton("Cancel")
        cancel.setAutoDefault(False)
        cancel.connect("clicked()", self.onCancel)
        actions.addWidget(self.okButton, 1)
        actions.addWidget(cancel)
        side.addLayout(actions)

        self.patientCombo.connect("currentIndexChanged(int)", self._onPatientChanged)
        self.studyCombo.connect("currentIndexChanged(int)", self._onStudyChanged)
        self.seriesCombo.connect("currentIndexChanged(int)", self._onSeriesChanged)

    def _log(self, text):
        self.log(text)
        self.logBox.appendPlainText(text)
        self.logBox.verticalScrollBar().setValue(self.logBox.verticalScrollBar().maximum)

    # ---------------- lists ----------------
    def _fillPatients(self):
        with slicer.util.WaitCursor():
            self.patients = self.lists.patients()
        self.patientCombo.blockSignals(True)
        self.patientCombo.clear()
        for patient in self.patients:
            self.patientCombo.addItem(patient["label"])
        index = next((i for i, p in enumerate(self.patients) if self.context["patientUID"] in p["uids"]), -1)
        if index < 0 and self.context["patientID"]:
            index = next((i for i, p in enumerate(self.patients) if p["id"] == self.context["patientID"]), -1)
        self.patientCombo.setCurrentIndex(max(index, 0) if self.patients else -1)
        self.patientCombo.blockSignals(False)
        if not self.patients:
            self.matchLabel.setText("<span style='color:#d04040'>The DICOM database holds no patients.</span>")
            return
        self._onPatientChanged(self.patientCombo.currentIndex)

    def _onPatientChanged(self, index):
        if self.running or index < 0 or index >= len(self.patients):
            return
        patient = self.patients[index]
        try:
            with slicer.util.WaitCursor():
                self.studies = self.lists.studies(patient["uids"])
        except Exception as e:
            logging.error(traceback.format_exc())
            self._log(f"ERROR: the studies of {patient['label']} could not be listed: {e}")
            self.studies = []
        withCt = sum(1 for study in self.studies if study["series"])
        self._log(f"{patient['label']}: {len(self.studies)} studies, {withCt} with a CT series"
                  + (f" ({len(patient['uids'])} database entries with this patient ID)"
                     if len(patient["uids"]) > 1 else ""))
        self.studyCombo.blockSignals(True)
        self.studyCombo.clear()
        for study in self.studies:
            mark = "  (this SPECT's study)" if study["uid"] == self.context["studyUID"] else ""
            self.studyCombo.addItem(study["label"] + mark)
        default = CR.defaultStudyIndex(self.studies, self.context)
        previousSeries = self.previous.get("seriesUID")
        for i, study in enumerate(self.studies):
            if previousSeries and any(s["uid"] == previousSeries for s in study["series"]):
                default = i
        self.studyCombo.setCurrentIndex(default)
        self.studyCombo.blockSignals(False)
        if not self.studies:
            self.seriesCombo.clear()
            self._setCt(None)
            self.matchLabel.setText("<span style='color:#d08000'>No studies for this patient in the database."
                                    "</span>")
            return
        self._onStudyChanged(self.studyCombo.currentIndex)

    def _onStudyChanged(self, index):
        if self.running or index < 0 or index >= len(self.studies):
            return
        self.series = self.studies[index]["series"]
        self.seriesCombo.blockSignals(True)
        self.seriesCombo.clear()
        for series in self.series:
            self.seriesCombo.addItem(series["label"])
        if not self.series:
            self.seriesCombo.blockSignals(False)
            self._setCt(None)
            self.matchLabel.setText("<span style='color:#d08000'>This study has no CT series - choose another "
                                    "study.</span>")
            return
        default = 0
        previousSeries = self.previous.get("seriesUID")
        for i, series in enumerate(self.series):
            if series["uid"] == previousSeries:
                default = i
        self.seriesCombo.setCurrentIndex(default)
        self.seriesCombo.blockSignals(False)
        self._onSeriesChanged(self.seriesCombo.currentIndex)

    def _onSeriesChanged(self, index):
        if self.running or index < 0 or index >= len(self.series):
            return
        study = self.studies[self.studyCombo.currentIndex]
        series = self.series[index]
        patient = self.patients[self.patientCombo.currentIndex] if self.patients else {"id": ""}
        match = CR.matchOf(series, study, self.context, patient.get("id", ""))
        self._log(f"CT: {study['label']} / {series['label']} ({match})")
        try:
            with slicer.util.WaitCursor():
                files = cleanCtFiles(series["files"], self._log)
                image = CR.readCtImage(files, PREVIEW_CT_SPACING_MM)
                import SimpleITK as sitk
                array = sitk.GetArrayFromImage(image).astype(np.float32)
        except Exception as e:
            logging.error(traceback.format_exc())
            self._log(f"ERROR: the CT could not be read: {e}")
            self._setCt(None)
            return
        self._setCt({"files": files, "image": image, "array": array, "ijkToRas": CR.sitkIjkToRas(image),
                     "series": series, "study": study, "match": match})

    def _setCt(self, ct):
        self.ct = ct
        self.registration = None
        hasCt = ct is not None
        for widget in (self.registerButton, self.centreButton, self.revertButton, self.okButton, *self.spins):
            widget.setEnabled(hasCt)
        if not hasCt:
            self.matchLabel.setText("")
            self._setMatrix(np.eye(4))
            self.render()
            return
        colour = {CR.MATCH_OTHER_PATIENT: "#d04040", CR.MATCH_OTHER_STUDY: "#d08000"}.get(ct["match"], "#2a9d4a")
        self.matchLabel.setText(f"<span style='color:{colour}'>{MATCH_TEXT[ct['match']]}</span>")
        stored = self.matrices.get(ct["series"]["uid"])
        self.openMatrix = np.array(stored, dtype=float) if stored is not None else np.eye(4)
        self._setMatrix(self.openMatrix)
        # start of the automatic registration: centres aligned (user's default), or where it was accepted earlier
        self.startCombo.setCurrentIndex(self.startCombo.findText(START_CURRENT if stored is not None
                                                                 else START_CENTRES))
        self.render()
        if CR.needsRegistration(ct["match"]) and ct["match"] != CR.MATCH_OTHER_PATIENT and stored is None:
            qt.QTimer.singleShot(50, self.onRegister)   # after the window has drawn the CT
        elif stored is not None:
            self.statusLabel.setText("The position accepted earlier for this SPECT. " + self._positionText())

    # ---------------- transform ----------------
    def _setMatrix(self, matrix):
        self.matrix = np.array(matrix, dtype=float)
        values = CR.rigidParameters(self.matrix, self.rotationCentre)
        for spin, value in zip(self.spins, values):
            spin.blockSignals(True)
            spin.setValue(float(value))
            spin.blockSignals(False)

    def _onSpinChanged(self, value=None):
        if self.ct is None or self.running:
            return
        parameters = [spin.value for spin in self.spins]
        self.matrix = CR.rigidMatrix(parameters, self.rotationCentre)
        self._moved("Manual adjustment")

    def _moved(self, what):
        self.statusLabel.setText(f"{what}. " + self._positionText())
        self.render()

    def _positionText(self):
        if CR.isIdentity(self.matrix, 1e-4):
            return "The CT is where its DICOM files place it."
        return "CT moved: " + CR.describeMatrix(self.matrix, self.rotationCentre) + "."

    def beginDrag(self):
        pass

    def dragMove(self, view, dx, dy):
        if self.ct is None or self.running:
            return
        scale = VIEW_SIZE / float(self.grid.pixels)
        self._setMatrix(CR.translated(self.matrix, self.grid.screenToWorldDelta(view, dx, dy, scale)))
        self._moved("Moved by hand")

    def dragRotate(self, view, dx):
        if self.ct is None or self.running or not dx:
            return
        pivot = np.array([self.slicePositions["sagittal"], self.slicePositions["coronal"],
                          self.slicePositions["axial"]])
        degrees = ROTATION_SIGN[view] * dx * DRAG_DEGREES_PER_PIXEL
        self._setMatrix(CR.rotatedAbout(self.matrix, CR.VIEW_AXES[view][2], degrees, pivot))
        self._moved("Rotated by hand")

    def onCentre(self):
        if self.ct is None:
            return
        self._setMatrix(CR.centredMatrix(self.matrix, self.ct["array"].shape, self.ct["ijkToRas"],
                                         self.nacArray.shape, self.nacIjkToRas))
        self._moved("Centred on the SPECT field")

    def onRevert(self):
        if self.ct is None:
            return
        self._setMatrix(self.openMatrix)
        self.registration = None
        self._moved("Changes reverted")

    # ---------------- registration ----------------
    def onRegister(self):
        if self.ct is None or self.running:
            return
        self.running = True
        self.cancelRequested = False
        for widget in (self.registerButton, self.centreButton, self.revertButton, self.okButton, self.patientCombo,
                       self.studyCombo, self.seriesCombo, *self.spins):
            widget.setEnabled(False)
        self.stopButton.setEnabled(True)
        start = self.startCombo.currentText
        quality = self.qualityCombo.currentText
        self._log(f"Registering the CT to the SPECT: rigid, start '{start}', quality {quality}...")
        lastUpdate = [0.0]

        def progress(text):
            self.progressLabel.setText(text)
            slicer.app.processEvents()

        def onIteration(info):
            now = time.time()
            if now - lastUpdate[0] < PROGRESS_INTERVAL_S:
                return
            lastUpdate[0] = now
            self.progressLabel.setText(f"{info['stage']}: level {info['levelMm']:g} mm ({info['level'] + 1} of "
                                       f"{info['levels']}), iteration {info['iteration']}, "
                                       f"{info['seconds']:.0f} s")
            slicer.app.processEvents()

        fixed = SR.ImageInput(self.nacArray, self.nacIjkToRas, SR.KIND_FUNCTIONAL)
        moving = SR.ImageInput(self.ct["array"], self.ct["ijkToRas"], SR.KIND_CT)
        try:
            result = SR.register(fixed, moving, self.matrix, SR.RIGID, FINAL_SPACING_MM, quality, None,
                                 STARTS[start], progress=progress, isCancelled=lambda: self.cancelRequested,
                                 samplingMode=SR.SAMPLING_PERCENT, onIteration=onIteration)
        except SR.RegistrationCancelled:
            self._log("Registration stopped; the CT stays where it was.")
            self.progressLabel.setText("Stopped.")
            result = None
        except Exception as e:
            logging.error(traceback.format_exc())
            self._log(f"ERROR: registration failed: {e}")
            self.progressLabel.setText("Failed (see the log).")
            result = None
        finally:
            self.running = False
            self.stopButton.setEnabled(False)
            for widget in (self.registerButton, self.centreButton, self.revertButton, self.okButton,
                           self.patientCombo, self.studyCombo, self.seriesCombo, *self.spins):
                widget.setEnabled(True)
        if result is None:
            return
        for note in result["notes"]:
            self._log(note)
        self._setMatrix(result["matrix"])
        self._registeredMatrix = np.array(self.matrix)
        self.registration = {"start": start, "quality": quality, "initialMetric": result["initialMetric"],
                             "finalMetric": result["finalMetric"], "refined": result["refined"]}
        text = (f"Registered in {result['seconds']:.0f} s, mutual information {result['initialMetric']:.4f} "
                f"→ {result['finalMetric']:.4f}" + ("" if result["refined"] else " (no improvement: kept)"))
        self._log(text + ". " + self._positionText())
        self.progressLabel.setText(text + ". Check the fusion; correct by hand if needed.")
        self._moved("Automatic registration")

    def onStop(self):
        self.cancelRequested = True

    # ---------------- views ----------------
    def _onSlice(self, view, value):
        self.slicePositions[view] = float(value)
        self.render()

    def stepSlice(self, view, step):
        spacing = float(np.min(np.linalg.norm(self.nacIjkToRas[:3, :3], axis=0)))
        slider = self.sliders[view]
        slider.setValue(int(round(slider.value + step * max(1.0, spacing))))

    def render(self):
        level, width = CT_WINDOWS.get(self.ctWindowCombo.currentText, CT_WINDOWS["Lung"])
        opacity = self.opacitySlider.value / 100.0
        windowFraction = self.windowSlider.value / 100.0
        for view in CR.VIEWS:
            points = self.grid.points(view, self.slicePositions[view])
            spect = CR.samplePlane(self.nacArray, self.nacIjkToRas, points, order=1)
            if self.ct is not None:
                ct = CR.samplePlane(self.ct["array"], self.ct["ijkToRas"], points, self.matrix, order=1,
                                    fill=CR.AIR_HU)
                rgb = display.fuse(spect, self.nacMax, display.ctGray(ct, level, width), opacity, windowFraction)
            else:
                rgb = display.colorize(spect, self.nacMax, self.petColors, windowFraction)
            self.views[view].setPixmap(self.renderer.toPixmap(rgb))
            axis = "RAS"[CR.VIEW_AXES[view][2]]
            self.infos[view].setText(f"{axis} {self.slicePositions[view]:+.0f} mm")

    # ---------------- result ----------------
    def onAccept(self):
        if self.ct is None or self.running:
            return
        ct = self.ct
        series = ct["series"]
        if ct["match"] == CR.MATCH_OTHER_PATIENT and not slicer.util.confirmYesNoDisplay(
                "This CT belongs to another patient than the SPECT. Use it anyway?", windowTitle="CT registration"):
            return
        self.matrices[series["uid"]] = np.array(self.matrix)
        label = f"{ct['study']['label']} / {series['label']}"
        if CR.isIdentity(self.matrix, 1e-4):
            match = {CR.MATCH_SAME_FRAME: "same frame of reference",
                     CR.MATCH_SAME_STUDY: "same study - check alignment"}.get(
                ct["match"], f"{ct['match']} - not registered, check alignment")
            self.result = {"files": ct["files"], "match": match, "label": f"{label} ({match})", "matrix": None,
                           "seriesUID": series["uid"], "description": series["description"], "details": ""}
            self.dialog.accept()
            return
        how = "automatic rigid" if self.registration else "manual"
        registered = self._lastRegisteredMatrix()
        if registered is not None and not np.allclose(self.matrix, registered, atol=1e-6):
            how = "automatic rigid + manual"
        details = (f"{how}; source series {series['uid']} ({ct['study']['label']}, {series['label']}); "
                   + CR.describeMatrix(self.matrix, self.rotationCentre)
                   + "; matrix " + " ".join(f"{v:.6g}" for v in self.matrix[:3].ravel()))
        if self.registration:
            details += (f"; mutual information {self.registration['initialMetric']:.4f} -> "
                        f"{self.registration['finalMetric']:.4f}")
        root = os.path.join(slicer.app.temporaryPath, "SPECTRecon", "RegisteredCT")
        CR.removeOldFolders(root)
        folder = CR.registeredCtFolder(root, series["uid"])
        try:
            with slicer.util.WaitCursor():
                files = CR.writeRegisteredCt(ct["files"], self.matrix, folder, self.context.get("frame", ""),
                                             f"{series['description']} (registered to SPECT)",
                                             note=f"Rigidly registered to a SPECT for attenuation correction: {details}",
                                             log=self._log)
        except Exception as e:
            logging.error(traceback.format_exc())
            self._log(f"ERROR: the registered CT could not be written: {e}")
            slicer.util.errorDisplay(f"The registered CT could not be written:\n{e}", windowTitle="CT registration")
            return
        match = f"{CR.REGISTERED_PREFIX} ({how})"
        self.result = {"files": files, "match": match, "label": f"{label} - registered to the SPECT",
                       "matrix": np.array(self.matrix), "seriesUID": series["uid"],
                       "description": series["description"], "details": details}
        self.dialog.accept()

    def _lastRegisteredMatrix(self):
        return getattr(self, "_registeredMatrix", None) if self.registration else None

    def onCancel(self):
        if self.running:
            self.cancelRequested = True
            return
        self.dialog.reject()

    def exec(self):
        """Show the window; returns the result dict or None. Also returns the matrices of every CT accepted here
        in self.matrices (for the next opening)."""
        try:
            qt.QTimer.singleShot(0, self._fillPatients)
            self.dialog.resize(3 * VIEW_SIZE + 460, VIEW_SIZE + 330)
            self.dialog.exec_()
        finally:
            self.renderer.cleanup()
            for view, mouse in zip(CR.VIEWS, self.filters):
                try:
                    self.views[view].removeEventFilter(mouse)
                except Exception:
                    pass
            try:
                self.dialog.removeEventFilter(self.guard)
            except Exception:
                pass
        return self.result
