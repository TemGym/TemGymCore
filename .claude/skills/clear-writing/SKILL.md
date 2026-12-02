---
name: clear-writing
description: How to write text that a person understands at the first reading. Use it before writing any prose: replies in the chat, notebook markdown cells, comments, docstrings, READMEs, design documents and commit messages. Use it also to review writing.
---

# Clear writing

DRAFT for David to edit.

The reader is a physicist who reads the text once, from the top, and who has not seen the
work behind it. The text is done when that reader understands each sentence at the first
pass, without reading it twice.

This skill applies to all prose: the replies in the chat, notebook markdown cells, comments,
docstrings, READMEs, documents in `design/` and commit messages. For code comments and
docstrings, the `readable-python` skill also applies. Its wording rules and this skill agree.

## Why this skill exists

Clark, Martin and Mahowald wrote "Why is AI-generated language so hard to understand?"
(2026, arXiv:2610.29162). They compared the text of nine frontier language models with human
text on the same topics. The models used more of six constructions that make human readers slow down.
These constructions save words. The models learn them because their training rewards correct
and short answers, and nothing rewards a reader who understands. The effect was largest in
long coding sessions, which is the kind of work done in this repository. Claude Opus 5.5 used
the constructions less than Opus 5, but it still used them more than people do.

Each construction makes a sentence shorter and harder to read. The rules below put back the
words that the reader needs.

## The six constructions to avoid

1. **A thing that does what a person does.** Some verbs need a person as their subject:
   see, know, want, ask, decide, promise, try, forget, hide, bite, eat and swallow. Do not
   give these verbs a thing as its subject. The reader expects a person or animal before these verbs and must read the
   sentence again. Write what physically happens.
   - Not: "The recording barely sees the focal length."
     Write: "A change of the focal length moves the beam in few of the recorded frames."
   - Not: "E9 decides."
     Write: "The result of E9 gives the answer."
   - Not: "The docstring promises that the function skips hidden files."
     Write: "The docstring says that the function skips hidden files."

   Verbs that machines and procedures do are fine: a fit adjusts, a script moves, a
   function returns, a lens focuses, a check fails.

2. **An object relative clause, most of all without "that".** In "the values the script
   changed", the reader holds "the values" in memory until the verb arrives. Use a clause
   whose subject is the noun it follows, or write two sentences. If an object relative clause
   stays, keep its "that".
   - Not: "The script restores the values it changed."
     Write: "The script restores each value that it changed."
   - Not: "the settings the fit never saw"
     Write: "the settings that were not in the fit" or "The fit did not use these settings."

3. **Long distances between words that belong together.** Keep the subject near its verb,
   and keep the verb near its object. Do not put a long phrase between them. Put the long
   part at the end of the sentence, or make it a second sentence.
   - Not: "The fit of the recording with the corrector off and the wide focus series at three
     DIFF rows passes E9."
     Write: "The fit passes E9. It fits the recording with the corrector off and with the wide
     focus series at three DIFF rows."

4. **Stacked nouns.** Three or more nouns in a row make the reader guess how they group, as
   in "Squad helps dog bite victim". Write at most two nouns in a row. Use "of", "for" or a
   verb to show how the rest connect.
   - Not: "the lens change recording focus series miss"
     Write: "the miss of the focus series in the recording of lens changes"

5. **A noun used as a verb.** "Pin a number", "gate the fit" and "footnote it" make the
   reader stop and convert the word. Use the plain verb.
   - Not: "Pin the held number by a measurement."
     Write: "Measure the held number."

6. **Rare word pairs and coined phrases.** A phrase that the reader has never seen, such as
   "reader-patience budget", costs time even when each word is common. Use the common
   words for the idea. A project term ("held number", "kept-back setting", "gold ruler") is
   fine when the README or glossary defines it. Use the term exactly, and define it the first
   time that a new reader meets it.

## Do not compress

The six constructions all come from one habit: the writer drops every word that is not
strictly necessary. People do not write this way. People spread the information evenly over
the sentence, so the reader never meets too much at once. Put back these words:

1. **The optional "that"** after verbs such as show, mean, say, find, assume and know, and in
   "so that". Write "The result shows that the fit is stable", not "The result shows the fit
   is stable". Write "so that the beam stays on the camera", not "so the beam stays".
2. **Articles and verbs.** A sentence has its subject, its verb and its articles. No notes
   in telegraph style, such as "Rehearsal: CL3 30693; ring 46.00 px (1.3 %)." Write "In the
   rehearsal, CL3 went to 30693. The 111 ring measured 46.00 px, 1.3 % below its true
   radius."
3. **"of" and "to".** Write "the roof of the old house" when the owner is long. Write "gave
   the result to the principal" when the receiver is new to the reader.
4. **One new fact per sentence.** Two numbers that need comparison can share a sentence. Five
   numbers cannot. Use a table for more than three numbers that the reader compares.

Do not pad. A sentence with no new fact is deleted. Spreading the information out is not
the same as adding words that say nothing.

## The structural rules

These rules come from Simplified Technical English (ASD-STE100), as in the `readable-python`
skill:

1. Full sentences, each with a full stop.
2. One idea per sentence, at most 25 words.
3. Active voice and simple tenses, unless the passive keeps a long subject from the start of
   the sentence. "The house was built by the contractors" is easier than "the house that the
   contractors built".
4. No semicolons. No colon or dash that joins two statements.
5. No rhetorical shapes ("X, not Y", "not just X but Y", "hence", "thus", "note that").
6. One name for one thing.
7. Keep the doubt that the facts have: "may", "about" and "is not known" stay.
8. No labels for steps of the work that the reader has not seen, such as "the check", "the
   measurement" or "the new values". Say what happens: which setting goes where, and
   what the result shows. A label is fine only when the text defines it first.
9. No bare "move". "CLA2 moves the pattern" is vague. Say how far and where ("the beam moves 40 px
   on the SightX"), or say how: CLA2 tilts the beam, CL3 rises 500 units.

## In the chat

The paper found that the constructions grow over a long conversation. Long sessions are the
riskiest place.

1. Start with the answer to the question. Then give the reasons.
2. Use the person's words and the project's terms. Do not invent a new name in a reply.
3. A list item is a full sentence or a short noun phrase. It is not a compressed clause with
   colons and semicolons.
4. Before you send a reply of more than ten lines, read it once as the reader. Look for the
   six constructions and for dropped words.

## Before handing over

1. Run the checker on each changed file of prose (`.md`, `.txt`, `.py`, `.ipynb`):
   `python .claude/skills/readable-python/scripts/check_comments.py <files>`.
   It flags long sentences, passive voice, semicolons and stacked nouns. It also flags a
   pattern of each construction of the paper, as level "look": `thing-does-what-people-do`,
   `dropped-that`, `relative-without-that` and `noun-as-verb`. The patterns are simple text
   matches, so that they miss many cases and flag some correct sentences. Read each finding and
   correct the sentence unless it is clear as it is.
2. Correct every finding of the level "fix" (the checker's word). Report the last line of the output.
3. Read the text once more as the reader, for the constructions that the checker cannot
   see: long distances between words, stacked nouns and coined phrases.
