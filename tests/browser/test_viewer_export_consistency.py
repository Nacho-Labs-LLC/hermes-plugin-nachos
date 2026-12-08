"""Visible decision/revision/digest/export eligibility must agree with the actual exported plan.

Approved proposals live in ``plan.approved`` (not ``plan.ledger``); asynchronous eligibility refresh
must be bound to the current session so stale successes AND stale errors are ignored. Synthetic
fixtures only; the real viewer runs in a real browser.
"""

from __future__ import annotations

import re

from viewer_ui import (
    DETAIL,
    click,
    error_text,
    export_plan,
    fill_verification,
    open_document,
    open_viewer,
    reverify,
    save_session,
    select,
    wait_decision,
    wait_revision,
)

SKILL = "p-skill-section"
FINDING = "f-skill-section"

# Wraps the (frozen) core API as it is assigned so tests can hold/release/reject exportPlan calls.
HOLD_SCRIPT = """(() => {
  let wrapped;
  window.__hold = false; window.__held = [];
  Object.defineProperty(window, 'NachosCore', { configurable: true,
    get() { return wrapped; },
    set(v) {
      wrapped = Object.assign({}, v, { exportPlan(s) {
        if (!window.__hold) { return v.exportPlan(s); }
        return new Promise((res, rej) => window.__held.push(
          { res, rej, real: () => v.exportPlan(s).then(res, rej) }));
      } });
    } });
})();"""


def row(vp, label):
    """The existing semantic detail row: the dd adjacent to the dt whose text is ``label``."""
    return vp.page.locator(f'{DETAIL} dt:text-is("{label}") + dd')


def status(vp) -> str:
    return row(vp, "export").inner_text()


def wait_status(vp, prefix, timeout=4000):
    vp.page.wait_for_function(
        "p => { const dt = [...document.querySelectorAll('[data-testid=detail] dt')]"
        ".find(n => n.textContent === 'export');"
        " return !!dt && dt.nextElementSibling.textContent.startsWith(p); }",
        arg=prefix,
        timeout=timeout,
    )


def accepted_digest(vp) -> str:
    return row(vp, "accepted digest").inner_text()


def visible_decision(vp) -> str:
    return row(vp, "decision").inner_text()


def heading_revision(vp) -> int:
    text = vp.page.locator(f"{DETAIL} h2").inner_text()
    return int(re.search(r"revision (\d+)", text).group(1))


def assert_agrees_with_plan(vp, pid, plan):
    """Visible decision/revision/digest/export text must match the actual exported plan."""
    approved = {a["proposal"]["id"]: a for a in plan["approved"]}
    ledger = {row["proposal_id"]: row for row in plan["ledger"]}
    assert set(approved).isdisjoint(ledger)
    shown = status(vp)
    if pid in approved:
        assert visible_decision(vp) == "accept"
        entry = approved[pid]
        assert shown == (
            f"approved (revision {entry['proposal']['revision']}, digest {entry['review_digest']})"
        )
        assert entry["proposal"]["revision"] == heading_revision(vp)
        assert entry["review_digest"] == accepted_digest(vp)
    else:
        assert shown.startswith(ledger[pid]["status"]), (shown, ledger[pid])
        assert not shown.startswith("approved")


def release(vp, index, mode="real"):
    vp.page.evaluate(
        "([i, m]) => { const h = window.__held[i]; if (m === 'real') { h.real(); }"
        " else { h.rej(new Error('boom')); } }",
        [index, mode],
    )


def test_visible_eligibility_agrees_with_exported_plan(viewer_page, viewer_html_path):
    vp = viewer_page
    open_viewer(vp, viewer_html_path)
    select(vp, SKILL)
    click(vp, "accept")
    wait_decision(vp, SKILL, "accept")
    wait_status(vp, "approved")  # approved entries come from plan.approved, not plan.ledger
    _, plan = export_plan(vp)
    assert_agrees_with_plan(vp, SKILL, plan)

    # edit -> invalidation: the old acceptance must disappear everywhere
    click(vp, "edit")
    vp.page.locator('[data-testid="edit-0-text"]').fill("EDITED\nsynthetic")
    click(vp, "save-edit")
    wait_revision(vp, SKILL, 2)
    wait_decision(vp, SKILL, "unreviewed")
    wait_status(vp, "unreviewed")
    _, plan = export_plan(vp)
    assert plan["approved"] == []
    assert visible_decision(vp) == "unreviewed"
    assert accepted_digest(vp) == "(none)"
    assert_agrees_with_plan(vp, SKILL, plan)

    # reverify -> re-accept
    click(vp, "edit")
    fill_verification(vp, FINDING)
    reverify(vp)
    wait_revision(vp, SKILL, 3)
    wait_status(vp, "unreviewed")
    click(vp, "accept")
    wait_decision(vp, SKILL, "accept")
    wait_status(vp, "approved")
    _, plan = export_plan(vp)
    assert_agrees_with_plan(vp, SKILL, plan)
    assert heading_revision(vp) == 3

    # other decisions agree too
    select(vp, "p-memory")
    click(vp, "defer")
    wait_decision(vp, "p-memory", "defer")
    wait_status(vp, "deferred")
    _, plan = export_plan(vp)
    assert_agrees_with_plan(vp, "p-memory", plan)
    assert save_session(vp)["schema"]


def test_accepted_but_blocked_proposal_is_not_shown_exportable(viewer_page, viewer_html_path):
    vp = viewer_page
    open_viewer(vp, viewer_html_path)
    select(vp, "p-dep-child")  # depends on p-dep-base, which stays unreviewed
    click(vp, "accept")
    wait_decision(vp, "p-dep-child", "accept")
    wait_status(vp, "blocked")
    _, plan = export_plan(vp)
    assert "p-dep-child" not in {a["proposal"]["id"] for a in plan["approved"]}
    assert_agrees_with_plan(vp, "p-dep-child", plan)
    assert visible_decision(vp) == "accept"
    assert not status(vp).startswith("approved")
    assert (
        "export blocked"
        in vp.page.locator('[data-testid="queue-item"][data-proposal="p-dep-child"]').inner_text()
    )


def test_resume_session_agrees_with_plan(viewer_page, viewer_html_path):
    vp = viewer_page
    open_viewer(vp, viewer_html_path)
    select(vp, SKILL)
    click(vp, "accept")
    wait_decision(vp, SKILL, "accept")
    wait_status(vp, "approved")
    saved = vp.capture_download(lambda: vp.page.locator('[data-testid="save-session"]').click())
    vp.page.reload()
    open_document(vp, saved, "Loaded reconciliation-session.json")
    select(vp, SKILL)
    wait_status(vp, "approved")
    _, plan = export_plan(vp)
    assert_agrees_with_plan(vp, SKILL, plan)


def test_delayed_refresh_is_generation_bound(viewer_page, viewer_html_path):
    vp = viewer_page
    vp.page.add_init_script(HOLD_SCRIPT)
    open_viewer(vp, viewer_html_path)
    vp.page.evaluate("window.__hold = true")

    # call 0: accept SKILL; eligibility is pending and must settle for the *reselected* detail
    select(vp, SKILL)
    click(vp, "accept")
    wait_decision(vp, SKILL, "accept")
    assert status(vp) == "(pending)"
    # call 1: invalidate by saving an edit (new session; stale eligibility cleared immediately)
    click(vp, "edit")
    vp.page.locator('[data-testid="edit-0-text"]').fill("EDITED\nsynthetic")
    click(vp, "save-edit")
    wait_revision(vp, SKILL, 2)
    assert status(vp) == "(pending)"
    assert visible_decision(vp) == "unreviewed"
    assert accepted_digest(vp) == "(none)"
    # call 2: a later session change
    select(vp, "p-memory")
    click(vp, "defer")
    wait_decision(vp, "p-memory", "defer")
    assert status(vp) == "(pending)"
    select(vp, SKILL)
    assert status(vp) == "(pending)"  # reselection while pending

    # edit buffer and focus survive the current refresh completing mid-edit
    click(vp, "edit")
    box = vp.page.locator('[data-testid="edit-0-text"]')
    box.fill("DIRTY BUFFER")
    box.focus()
    release(vp, 2)
    wait_status(vp, "unreviewed")
    assert box.input_value() == "DIRTY BUFFER"
    assert vp.page.evaluate("document.activeElement?.dataset.testid") == "edit-0-text"

    # stale successes from earlier sessions (call 0 holds the old acceptance) are ignored
    release(vp, 0)
    release(vp, 1)
    vp.page.wait_for_timeout(300)
    assert status(vp).startswith("unreviewed")  # no stale acceptance after invalidation
    assert visible_decision(vp) == "unreviewed"
    assert accepted_digest(vp) == "(none)"
    assert box.input_value() == "DIRTY BUFFER"
    assert error_text(vp) == ""
    click(vp, "cancel-edit")

    _assert_stale_rejection_ignored_current_settles(vp)


def _assert_stale_rejection_ignored_current_settles(vp):
    # stale rejection is ignored; current-generation rejection settles visibly
    select(vp, "p-multi")
    click(vp, "reject")  # call 3
    wait_decision(vp, "p-multi", "reject")
    click(vp, "defer")  # call 4
    wait_decision(vp, "p-multi", "defer")
    release(vp, 4)
    wait_status(vp, "deferred")
    release(vp, 3, "reject")  # stale error
    vp.page.wait_for_timeout(300)
    assert error_text(vp) == ""
    assert status(vp).startswith("deferred")
    click(vp, "reject")  # call 5, current generation, rejected
    wait_decision(vp, "p-multi", "reject")
    release(vp, 5, "reject")
    vp.page.wait_for_function(
        "document.querySelector('[data-testid=error]').textContent.includes('unavailable')"
    )
    assert status(vp) == "(unavailable)"  # pending settles
    vp.assert_isolated()
