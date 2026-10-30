# Findings (draft for section 18 of `data_explore.ipynb`)

**Terms.** A *request* is what the user says. The *correct answer* is the list of actions (tool calls) the assistant should take for it, for example "search the contacts, then send a message". Figures are for the training set unless marked *test*. The number in brackets is the notebook section that shows the result.

**Duplicates.** A line marked **⚠ dup-N** says nearly the same as another line with the same tag. They sit next to each other so you can merge or drop them. The table at the end lists them.

---

## 1. The data

**F1.** There are 1,545 training requests (with correct answers) and 634 test requests (audio and context only). Each one comes with the user's profile, installed apps, earlier conversation and saved data (calendar, contacts, balances). (1, 2)

**F2.** ⚠ dup-1 The data is clean: nothing is missing, no id repeats, every audio file and saved-data file exists, and every action in the answers uses an app the user has installed. Only one request text appears twice. (2, 10.1, 16)

**F3.** ⚠ dup-1 Ids used in the answers can be found in the user's saved data in 99.7% of 300 checked cases. The one exception is `train_1696`. (15.3)

**F4.** Train and test look alike. Cities: Hà Nội about half (51% train, 53% test), TP.HCM 22-23%, Đà Nẵng 13-16%, Cần Thơ and Huế 5-6% each. Apps per request: 9.2 vs. 8.5; tools: 32.5 vs. 30.7. (4, 8.3)

## 2. Apps and tools

**F5.** Contacts, calendar and reminders are installed for about 55-57% of the requests; lottery, exchange rate and package tracking for only 4-6%. (4)

**F6.** ⚠ dup-2 Every app always comes with the same set of tools, so the number of tools only repeats the number of apps. (5.1)

**F7.** ⚠ dup-2 More installed apps go with more steps: about 1.5 actions per request at 5 apps and 3.8 at 15 apps (correlation 0.46). The tool count behaves the same way, for the reason in F6. (17)

**F8.** Some test-only apps are installed together: pantry with shopping list (4.7 times more often than chance), grocery with recipes (3.6). Others never meet: event tickets with flights, e-commerce with translator. (6)

**F9.** ⚠ dup-3 21 apps appear only in training (for example home security, door lock, library, fitness) and 11 only in test (grocery, recipes, pantry, parking, stocks, translator, public transit, train and bus tickets, e-commerce, event tickets, habit tracker). (8.1)

**F10.** ⚠ dup-3 The same split holds for tools: the tools of those 21 apps exist only in training. The app-frequency chart shows it as bars of 0% on one side. (8.1, 8.2)

**F11.** The catalog has 147 tools: 84 change data, 62 only read, and 1 asks the user a question. 65 tools need an id taken from another app (58 of them change data), most often from contacts, smart-home devices and chats. (13.1, 13.2)

## 3. What the assistant is asked to do

**F12.** 71% of the requests change data (1,093), 8% only read information (124), 14% end with a question back to the user (217), and 7% need no action at all (111). (7.3)

**F13.** A request takes 2.3 actions on average, and up to 6. Requests that change data average 2.6. The most used action is searching contacts (234 times), then asking back (217) and switching lights (126). (7.3)

**F14.** ⚠ dup-4 Many tasks follow "search first, then act": get the lights then change them (78), find a contact then send a message (66), list beneficiaries then transfer (56), list chats then send (50). (7.1)

**F15.** ⚠ dup-4 78% of the 1,225 actions that need an id come after a search. The exceptions are phone calls (47%) and bike reservations (52%). (13.3)

**F16.** ⚠ dup-4 The relationship charts say the same from another side: 1,073 of the 1,545 requests contain at least one search step, about 71% of data-changing actions are preceded by one, and 1,172 requests end up changing data. (relationship charts)

**F17.** ⚠ dup-5 Installed does not mean used. An installed app is called in only 4% (fuel price) to 57% (bill payment) of the requests that have it, so most installed apps are distractors. (7.1, relationship charts)

**F18.** Tools that only list or fetch are always called with no arguments, for example the alarm list, bank balance and bill list. (15.1)

**F19.** Half of the argument values are free text (48%), a quarter are ids (24%), 13% are dates or times, 7% are numbers and 7% are lists. (15.2)

**F20.** Changing data touches predictable places: alarms are added (77), transactions are added (59), tasks are added (39), and bank account records are updated (64). (14.3)

**F21.** A payment also moves the wallet. In 20 requests the data that changed belongs to an app the action did not name; in 19 of them a bill payment also changed the e-wallet. (14.4)

## 4. Questions back to the user, and requests with no action

**F22.** 14% of the requests end with a question back. The most common moment for it is right after a contact search (74 times a search is followed directly by a question). (7.3, 7.1)

**F23.** Vocabulary cannot flag these questions. Most request types have words of their own, but the question-only group has none that stand out. (9.4)

**F24.** Requests that need no action are often withdrawals: the group is marked by words like "thôi" and "khỏi" ("never mind", "no need"). (9.2, 9.4)

**F25.** Requests that mention a time more often end with a question back: 41%, against 26-27% in the other groups. (12.3)

## 5. Words and speech

**F26.** Requests are short: about 22 words (97 characters) on average. (9.1)

**F27.** The audio is uniform: every file is 16 kHz mono. A final request lasts 7 seconds on average (median 6.9, from 1.7 to 22), and earlier turns are shorter (3-4 seconds). People speak about 3.2 words per second (1.1 to 5.6). (10.2, 10.3)

**F28.** Each request type has its own vocabulary: "đèn" appears in 80% of smart-home requests, "mưa" in 85% of weather requests and "nhắc" in 98% of reminder requests. (9.4)

**F29.** ⚠ dup-6 Longer requests need more steps: about 18 words for one action and 29 words for five. (9.5)

**F30.** ⚠ dup-6 The same link as a number: request length and number of actions have a correlation of 0.47. (17)

## 6. Earlier conversation (history)

**F31.** ⚠ dup-7 About two thirds of the requests come with earlier conversation, in both train (66%) and test (66%). (8.3, 11.7)

**F32.** With history, a request less often needs no action (5% vs. 11%), more often changes data (73% vs. 66%), and takes fewer steps (2.2 vs. 2.5). (11.1)

**F33.** The history is often unrelated to the new request (for example a TV channel change followed by a bill search). Sometimes it is the first half of a task: flight search then booking, subscription list then cancel, bike search then reservation. (11.6)

**F34.** ⚠ dup-8 A rough check finds that 36% of the requests with history reuse a value from it. (11.4)

**F35.** ⚠ dup-8 A second check, on words such as "đó" and "nó", gives 48% with history and 42% without. The two groups are too close for this check to separate them. (11.5)

**F36.** The most common history tools are the same in train and test: contacts search, smart-home status, calendar list. (11.7)

**F37.** The length of the history says nothing about the number of actions (correlation -0.01), although it grows a little with the number of apps (0.24). (17)

## 7. Time and place

**F38.** All requests use one time zone (+07:00), and dates run from 20 September to 20 December 2026 in both splits. 28% of the requests mention a relative time ("mai", "tối nay"), and the dates in the answers follow from the request time (for example "mai" on 28 November becomes 29 November). (12.1-12.4)

**F39.** ⚠ dup-9 Location adds nothing beyond the city: each of the five cities has exactly one coordinate pair. (12.5)

**F40.** ⚠ dup-9 The city agrees with the home address in 96% of the requests and with the work address in 89%. (12.6)

**F41.** ⚠ dup-9 The city has only a small effect on what is asked. The share of questions back goes from 10% (Hà Nội) to 21% (Đà Nẵng); Cần Thơ and Huế are small groups (92 and 77 requests). Weekday and hour are also weak. (17, relationship charts)

## 8. Overall picture from the relationship screen

**F42.** Across all input-output pairs, the strongest links (Cramér's V about 0.2 to 0.34) are the number of apps and tools, whether there is history, and the request length. City, weekday and hour stay at 0.16 or lower. This repeats F7, F29/F30 and F39-F41 in one chart. (relationship charts)

---

## Duplicates at a glance

| Tag | Findings | What overlaps | Where |
|---|---|---|---|
| dup-1 | F2, F3 | "Data is consistent": three checks of the same kind | 5.1, 10.1, 15.3, 16 |
| dup-2 | F6, F7 (and part of F42) | Tool count is the same information as app count, so any link of tools to steps repeats the link of apps | 5.1, 17, relationship charts |
| dup-3 | F9, F10 | Same fact (apps and tools only in one split), once for apps and once for tools; the 8.2 chart shows it a third time | 8.1, 8.2 |
| dup-4 | F14, F15, F16 | "Look up first, then act", seen as sequences, as a lookup rate, and in two charts | 7.1, 13.3, relationship charts |
| dup-5 | F17 | The installed-vs-used picture appears twice in the notebook (7.1 and the relationship charts) | 7.1, relationship charts |
| dup-6 | F29, F30 (and part of F42) | Request length and number of actions, once as a table and once as a correlation | 9.5, 17 |
| dup-7 | F31 | Share of requests with history appears in two places | 8.3, 11.7 |
| dup-8 | F34, F35 | Two checks for the same question, "does the request depend on the history?" | 11.4, 11.5 |
| dup-9 | F39, F40, F41 (and part of F42) | "The city and place add little", from three angles | 12.5, 12.6, 17 |
