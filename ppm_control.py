"""The pixels-per-mm control shared by the Chromatophores, Activation and Customized tabs.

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

    def __init__(self, dataset_sel, where, width=220, help_text=True, **kw):
        super().__init__(**kw)
        self.dataset_sel, self.where = dataset_sel, where
        self._doc = pn.state.curdoc
        self._loading = False
        self._local = False                          # value from a settings file, not the recording (Activation)
        self.input = pn.widgets.FloatInput(name='Pixels per mm (of the original video)', value=0.0, start=0.0,
                                           step=1.0, width=width)
        self.set_btn = pn.widgets.Button(name='Set', button_type='primary', width=70)
        self.cancel_btn = pn.widgets.Button(name='Cancel', width=80)
        self.confirm = pn.pane.Markdown('', margin=(0, 5, 0, 10), width=width,
                                        styles={'background': '#fff4d6', 'border-radius': '4px', 'padding': '2px 6px'})
        self.note = pn.pane.Markdown('', margin=(0, 5, 5, 10), width=width)
        # what the value is, written out under the box (left out where the tab already explains it)
        self.help = pn.pane.Markdown(HELP, margin=(0, 5, 5, 10), width=width, visible=help_text,
                                     styles={'font-size': '0.9em', 'color': '#555'})
        self.buttons = pn.Row(self.set_btn, self.cancel_btn, visible=False)
        self.confirm.visible = False
        self.input.param.watch(self._propose, 'value')
        self.set_btn.on_click(self._set)
        self.cancel_btn.on_click(self._cancel)
        dataset_sel.param.watch(self.load, 'value')
        ps.subscribe(self._changed_elsewhere)
        self.load()

    # ── showing the saved value ────────────────────────────────────────────────
    def load(self, *_):
        """Show the value saved for the chosen dataset's recording (also after a change made elsewhere)."""
        ds = self.dataset_sel.value
        v, src = ps.px_per_mm(ds)
        self._local = False
        self._show(v)
        self.note.object = (f'*From {src}.*' if v else '*Unknown for this video: type it and press Set.*')

    def use_local(self, v, source):
        """Show a value that is not the recording's (e.g. from an Activation settings file); it is used but not saved
        unless Set is pressed."""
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
        ds = self.dataset_sel.value
        rec = ps.recording_of(ds)
        sharing = ps.datasets_of_recording(rec['recording']) if rec else [ds]
        old = f'{self.value:.10g}' if self.value else 'unknown'
        self.confirm.object = (f'**Change {old} → {new:.10g} px/mm** for '
                               + (f'`{rec["recording"]}`' if rec else f'`{ds}`')
                               + f' ({len(sharing)} dataset{"s" if len(sharing) != 1 else ""}: '
                               + ', '.join(sharing[:4]) + (' …' if len(sharing) > 4 else '')
                               + '). Every tab will use it. Press **Set**, or **Cancel**.')
        self.buttons.visible = self.confirm.visible = True

    def _set(self, _):
        ds = self.dataset_sel.value
        if not ds:
            return
        ps.set_px_per_mm(ds, float(self.input.value or 0), by=self.where)   # notifies every control, this one too
        self.load()

    def _cancel(self, _):
        if self._local:
            self._show(self.value)
        else:
            self.load()

    # ── a change made somewhere else ───────────────────────────────────────────
    def _changed_elsewhere(self, dataset, recording, value):
        ds = self.dataset_sel.value
        if not ds:
            return
        rec = ps.recording_of(ds)
        if not ((recording and rec and rec['recording'] == recording) or (not recording and dataset == ds)):
            return
        if self._doc is not None:
            self._doc.add_next_tick_callback(self.load)   # on this browser session's own thread
        else:
            self.load()

    def panel(self):
        return pn.Column(self.input, self.confirm, self.buttons, self.note, self.help, margin=0)
