"""The pixels-per-mm control.  It is entered in one place, the Datasets tab (editable=True); the Chromatophores,
Activation and Advanced Analytics tabs show the value read-only (editable=False) and follow every change at once.

One value per original recording (params_store.px_per_mm), so a change made anywhere is the value everywhere:

- A change is deliberate: typing a new number only proposes it.  The control then says what would change - the old and
  the new value and which datasets share that video - and nothing is saved until **Set** is pressed (**Cancel** puts
  the saved value back).  So a slip of the keyboard cannot silently rescale every result.
- Every open view follows at once: setting the value notifies every control (every tab, every browser window of this
  dashboard showing a dataset of the same video), which shows the new value and redraws what depends on it.

`value` (a param) is the value in force for the chosen dataset; views bind to it (pn.bind(..., ctl.param.value)).
"""
import panel as pn
import param

import params_store as ps

HELP = ('Pixels per mm of the ORIGINAL video (a crop keeps the pixel size, so a cropped copy uses its original\'s '
        'value). There is one value per video, shared by every dataset made from it on every tab: areas in mm², '
        'rates, distances and speeds all use it. Type a new value, check what it changes, then press Set.')


class PpmControl(param.Parameterized):
    value = param.Number(default=0.0, doc='pixels per mm in force for the chosen dataset (0 = unknown)')

    def __init__(self, dataset_sel, where, width=220, help_text=True, editable=True, by_recording=False, **kw):
        super().__init__(**kw)
        self.dataset_sel, self.where = dataset_sel, where
        self._doc = pn.state.curdoc
        self._loading = False
        self._local = False                          # value from a settings file, not the recording (Activation)
        self.editable = editable
        self.by_recording = by_recording             # dataset_sel holds an original video's name, not a dataset
        # read-only tabs: one line with the value and where it is changed
        self.readonly = pn.pane.Markdown('', margin=(5, 5, 5, 10), width=width, visible=not editable)
        self.input = pn.widgets.FloatInput(name='Pixels per mm (of the original video)', value=0.0, start=0.0,
                                           step=1.0, width=width)
        self.set_btn = pn.widgets.Button(name='Set', button_type='primary', width=70)
        self.cancel_btn = pn.widgets.Button(name='Cancel', width=80)
        self.confirm = pn.pane.Markdown('', margin=(0, 5, 0, 10), width=width,
                                        styles={'background': '#fff4d6', 'border-radius': '4px', 'padding': '2px 6px'})
        self.note = pn.pane.Markdown('', margin=(0, 5, 5, 10), width=width)
        # what the value is, written out under the box (left out where the tab already explains it)
        self.help = pn.pane.Markdown(HELP, margin=(0, 5, 5, 10), width=width, visible=help_text and editable,
                                     styles={'font-size': '0.9em', 'color': '#555'})
        self.buttons = pn.Row(self.set_btn, self.cancel_btn, visible=False)
        self.confirm.visible = False
        self.input.visible = self.note.visible = editable
        self.input.param.watch(self._propose, 'value')
        self.set_btn.on_click(self._set)
        self.cancel_btn.on_click(self._cancel)
        dataset_sel.param.watch(self.load, 'value')
        ps.subscribe(self._changed_elsewhere)
        self.load()

    # ── the video the control is about ─────────────────────────────────────────
    def _recording(self):
        sel = self.dataset_sel.value
        if self.by_recording:
            return sel or None
        rec = ps.recording_of(sel) if sel else None
        return rec['recording'] if rec else None

    def _value(self):
        if self.by_recording:
            return ps.px_per_mm_of_recording(self._recording())
        return ps.px_per_mm(self.dataset_sel.value)

    # ── showing the saved value ────────────────────────────────────────────────
    def load(self, *_):
        """Show the value saved for the chosen video (also after a change made elsewhere)."""
        v, src = self._value()
        self._local = False
        self._show(v)
        self.note.object = (f'*From {src}.*' if v else '*Unknown for this video: type it and press Set.*')
        self.readonly.object = (f'**Pixels per mm:** {v:.10g} (of the original video; set on the **2 Datasets** tab)'
                                if v else '**Pixels per mm:** unknown for this video; set it on the **2 Datasets** tab '
                                          '(until then, areas and distances stay in pixels).')

    def use_local(self, v, source):
        """Show a value that is not the recording's (e.g. from an Activation settings file); it is used but not saved
        unless Set is pressed.  On a read-only tab the video's own value wins; a settings file's value is used only
        when the video has none."""
        if not self.editable:
            if self._value()[0] or not v:
                return
            self._local = True
            self._show(float(v))
            self.readonly.object = (f'**Pixels per mm:** {float(v):.10g} from {source}; the video has no value yet '
                                    '(set it on the **2 Datasets** tab to save it for every tab).')
            return
        self._local = True
        self._show(float(v or 0))
        self.note.object = f'*From {source} (not saved for the video; press Set to save it).*' if v else self.note.object

    def _show(self, v):
        self._loading = True
        try:
            self.input.value = v
            self.value = v
        finally:
            self._loading = False
        self.buttons.visible = self.confirm.visible = False

    # ── proposing, setting, cancelling ─────────────────────────────────────────
    def _propose(self, event):
        if self._loading:
            return
        new = float(event.new or 0)
        if new == self.value and not self._local:
            self.buttons.visible = self.confirm.visible = False
            return
        rec = self._recording()
        sharing = ps.datasets_of_recording(rec) if rec else []
        old = f'{self.value:.10g}' if self.value else 'unknown'
        self.confirm.object = (f'**Change {old} → {new:.10g} px/mm** for `{rec}` ('
                               + (f'{len(sharing)} dataset{"s" if len(sharing) != 1 else ""}: '
                                  + ', '.join(sharing[:4]) + (' …' if len(sharing) > 4 else '')
                                  if sharing else 'no datasets yet; new ones will use it')
                               + '). Every tab will use it. Press **Set**, or **Cancel**.')
        self.buttons.visible = self.confirm.visible = True

    def _set(self, _):
        rec = self._recording()
        if not rec:
            return
        ps.set_px_per_mm_recording(rec, float(self.input.value or 0), by=self.where,
                                   dataset=None if self.by_recording else self.dataset_sel.value)
        self.load()                                  # (every other control is notified too)

    def _cancel(self, _):
        if self._local:
            self._show(self.value)
        else:
            self.load()

    # ── a change made somewhere else ───────────────────────────────────────────
    def _changed_elsewhere(self, dataset, recording, value):
        if not self.dataset_sel.value or not recording or self._recording() != recording:
            return
        if self._doc is not None:
            self._doc.add_next_tick_callback(self.load)   # on this browser session's own thread
        else:
            self.load()

    def panel(self):
        return pn.Column(self.readonly, self.input, self.confirm, self.buttons, self.note, self.help, margin=0)
