//! EventKit, over every account on the device. Its objects stay on the thread of the call.

use std::sync::mpsc;
use std::time::Duration;

use block2::RcBlock;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::Bool;
use objc2::{ClassType, sel};
use objc2_event_kit::{EKAlarm, EKAuthorizationStatus, EKCalendar, EKCalendarItem, EKEntityType, EKEvent, EKEventStore, EKReminder, EKSpan};
use objc2_foundation::{NSArray, NSCalendar, NSCalendarIdentifierGregorian, NSDate, NSDateComponentUndefined, NSDateComponents, NSError, NSString};

use super::times::{self, Moment};
use super::{Access, Change, Event, Kind, Store, Todo};

/// How long the person has to answer the system's question.
const ANSWER: Duration = Duration::from_secs(60);
/// How long the system may take for its to-dos.
const FETCH: Duration = Duration::from_secs(20);

struct Kit(Retained<EKEventStore>);

/// Runs `f` with a fresh view of what the system has.
pub fn with<R>(f: impl FnOnce(&dyn Store) -> R) -> R {
    // SAFETY: plain initialisation, allowed on any thread.
    autoreleasepool(|_| f(&Kit(unsafe { EKEventStore::new() })))
}

fn zone(at: i64) -> i64 {
    crate::host::services::zone_offset_minutes(String::new(), at as f64) as i64 * 60
}

fn ms(date: &NSDate) -> i64 {
    (date.timeIntervalSince1970() * 1000.0).round() as i64
}

fn date(at: i64) -> Retained<NSDate> {
    NSDate::dateWithTimeIntervalSince1970(at as f64 / 1000.0)
}

fn words(text: Option<Retained<NSString>>) -> String {
    text.map(|text| text.to_string()).unwrap_or_default()
}

/// A text to keep, or none in place of an empty one.
fn kept(text: &str) -> Option<Retained<NSString>> {
    (!text.is_empty()).then(|| NSString::from_str(text))
}

fn said(error: &NSError) -> String {
    format!("The calendar didn't save it: {}", error.localizedDescription())
}

// SAFETY, for all calls into EventKit below: the objects come from a store that lives as long as the call, are used on
// this thread only, and every argument has the type its header names.

fn event(from: &EKEvent) -> Event {
    unsafe {
        let calendar = from.calendar();
        let calendar = calendar.as_deref();
        let source = calendar.and_then(|calendar| calendar.source());
        // One the person organises has them as its organizer.
        let organized = from.organizer().is_some_and(|who| !who.isCurrentUser());
        Event {
            id: words(from.eventIdentifier()),
            title: from.title().to_string(),
            start: ms(&from.startDate()),
            end: ms(&from.endDate()),
            all_day: from.isAllDay(),
            calendar: calendar.map(|calendar| calendar.title().to_string()).unwrap_or_default(),
            account: source.map(|source| source.title().to_string()).unwrap_or_default(),
            location: words(from.location()),
            notes: words(from.notes()),
            modified: from.lastModifiedDate().map_or(0, |at| ms(&at)),
            recurring: from.hasRecurrenceRules() || from.isDetached(),
            attendees: from.hasAttendees(),
            writable: calendar.is_some_and(|calendar| calendar.allowsContentModifications()),
            others: organized,
            followed: calendar.is_some_and(|calendar| calendar.isSubscribed()),
        }
    }
}

fn todo(from: &EKReminder) -> Todo {
    unsafe {
        let due = from.dueDateComponents().and_then(|due| {
            let known = |part: isize| (part != NSDateComponentUndefined).then_some(part as i64);
            let day = times::parse(&format!("{:04}-{:02}-{:02}", known(due.year())?, known(due.month())?, known(due.day())?), &zone)?;
            match (day, known(due.hour())) {
                (Moment::Day(day), Some(hour)) => {
                    let wall = day * 86_400_000 + (hour * 60 + known(due.minute()).unwrap_or(0)) * 60_000;
                    // A to-do with a zone of its own is due by that.
                    let at = match due.timeZone() {
                        Some(own) => times::instant(wall, &|at| own.secondsFromGMTForDate(&date(at)) as i64),
                        None => times::instant(wall, &zone),
                    };
                    Some(Moment::At(at, true))
                }
                (day, _) => Some(day),
            }
        });
        Todo { id: from.calendarItemIdentifier().to_string(), title: from.title().to_string(), list: from.calendar().map(|list| list.title().to_string()).unwrap_or_default(), notes: words(from.notes()), due, completed: from.isCompleted() }
    }
}

/// `at` as Reminders keeps when something is due: the parts of a clock here.
fn components(at: Moment) -> Retained<NSDateComponents> {
    let parts = NSDateComponents::new();
    // SAFETY: a constant of Foundation, and an identifier the system knows.
    parts.setCalendar(NSCalendar::calendarWithIdentifier(unsafe { NSCalendarIdentifierGregorian }).as_deref());
    let (day, minutes) = match at {
        Moment::Day(day) => (day, None),
        Moment::At(at, _) => (times::day_of(at, &zone), Some((at + zone(at) * 1000).rem_euclid(86_400_000) / 60_000)),
    };
    let (year, month, day) = times::date(day);
    (parts.setYear(year as isize), parts.setMonth(month as isize), parts.setDay(day as isize));
    if let Some(minutes) = minutes {
        (parts.setHour((minutes / 60) as isize), parts.setMinute((minutes % 60) as isize));
    }
    parts
}

impl Kit {
    /// The calendar or list called `name` that takes changes, or the one the person chose for new ones.
    fn place(&self, kind: Kind, name: Option<&str>) -> Result<Retained<EKCalendar>, String> {
        let (entity, what) = match kind {
            Kind::Events => (EKEntityType::Event, "calendar"),
            Kind::Todos => (EKEntityType::Reminder, "list"),
        };
        unsafe {
            let Some(name) = name else {
                let usual = if kind == Kind::Events { self.0.defaultCalendarForNewEvents() } else { self.0.defaultCalendarForNewReminders() };
                return usual.ok_or_else(|| format!("This device has no {what} for new ones."));
            };
            let all: Vec<_> = self.0.calendarsForEntityType(entity).iter().filter(|one| one.allowsContentModifications()).collect();
            let found = all.iter().find(|one| one.title().to_string().to_lowercase() == name.to_lowercase()).cloned();
            found.ok_or_else(|| format!("There is no {what} called {name} that takes changes. There are: {}.", all.iter().map(|one| one.title().to_string()).collect::<Vec<_>>().join(", ")))
        }
    }

    fn save(&self, event_: &EKEvent) -> Result<Event, String> {
        unsafe { self.0.saveEvent_span_commit_error(event_, EKSpan::ThisEvent, true) }.map_err(|error| said(&error))?;
        Ok(event(event_))
    }
}

fn put(item: &EKCalendarItem, title: Option<&String>, location: Option<&String>, notes: Option<&String>) {
    unsafe {
        if let Some(title) = title {
            item.setTitle(Some(&NSString::from_str(title)));
        }
        if let Some(location) = location {
            item.setLocation(kept(location).as_deref());
        }
        if let Some(notes) = notes {
            item.setNotes(kept(notes).as_deref());
        }
    }
}

fn set_time(event: &EKEvent, time: Option<(i64, i64, bool)>) {
    if let Some((start, end, all_day)) = time {
        unsafe {
            event.setAllDay(all_day);
            event.setStartDate(Some(&date(start)));
            event.setEndDate(Some(&date(end)));
        }
    }
}

impl Store for Kit {
    fn access(&self, kind: Kind, ask: bool) -> Access {
        let entity = if kind == Kind::Events { EKEntityType::Event } else { EKEntityType::Reminder };
        let now = || match unsafe { EKEventStore::authorizationStatusForEntityType(entity) } {
            EKAuthorizationStatus::FullAccess => Access::Granted,
            EKAuthorizationStatus::NotDetermined => Access::Unasked,
            _ => Access::Denied,
        };
        if now() != Access::Unasked || !ask {
            return now();
        }
        let (sender, answered) = mpsc::channel();
        let done = RcBlock::new(move |_: Bool, _: *mut NSError| {
            let _ = sender.send(());
        });
        let done = RcBlock::as_ptr(&done);
        unsafe {
            // Before iOS 17 and macOS 14 there was one kind of access.
            let full = EKEventStore::class().instance_method(sel!(requestFullAccessToEventsWithCompletion:)).is_some();
            match kind {
                #[allow(deprecated)]
                _ if !full => self.0.requestAccessToEntityType_completion(entity, done),
                Kind::Events => self.0.requestFullAccessToEventsWithCompletion(done),
                Kind::Todos => self.0.requestFullAccessToRemindersWithCompletion(done),
            }
        }
        let _ = answered.recv_timeout(ANSWER);
        let answer = now();
        if answer == Access::Granted {
            // It was made while nothing could be seen.
            unsafe { self.0.reset() };
        }
        answer
    }

    fn events(&self, from: i64, to: i64) -> Result<Vec<Event>, String> {
        unsafe {
            let which = self.0.predicateForEventsWithStartDate_endDate_calendars(&date(from), &date(to), None);
            // One that ends as the time begins isn't in it.
            Ok(self.0.eventsMatchingPredicate(&which).iter().map(|found| event(&found)).filter(|event| event.end > from || event.start >= from).collect())
        }
    }

    fn event(&self, id: &str) -> Result<Option<Event>, String> {
        Ok(unsafe { self.0.eventWithIdentifier(&NSString::from_str(id)) }.map(|found| event(&found)))
    }

    fn create(&self, new: &Change) -> Result<Event, String> {
        let calendar = self.place(Kind::Events, new.calendar.as_deref())?;
        let made = unsafe { EKEvent::eventWithEventStore(&self.0) };
        put(&made, new.title.as_ref(), new.location.as_ref(), new.notes.as_ref());
        set_time(&made, new.time);
        unsafe { made.setCalendar(Some(&calendar)) };
        self.save(&made)
    }

    fn change(&self, id: &str, change: &Change) -> Result<Event, String> {
        let found = unsafe { self.0.eventWithIdentifier(&NSString::from_str(id)) }.ok_or("That event is gone.")?;
        put(&found, change.title.as_ref(), change.location.as_ref(), change.notes.as_ref());
        set_time(&found, change.time);
        self.save(&found)
    }

    fn todos(&self, completed: Option<i64>) -> Result<Vec<Todo>, String> {
        let (sender, found) = mpsc::channel();
        let done = RcBlock::new(move |all: *mut NSArray<EKReminder>| {
            // What leaves the block is plain data: the to-dos themselves stay on the system's thread.
            let all = unsafe { all.as_ref() }.map(|all| all.iter().map(|one| todo(&one)).collect::<Vec<_>>());
            let _ = sender.send(all);
        });
        unsafe {
            let which = match completed {
                Some(since) => self.0.predicateForCompletedRemindersWithCompletionDateStarting_ending_calendars(Some(&date(since)), None, None),
                None => self.0.predicateForIncompleteRemindersWithDueDateStarting_ending_calendars(None, None, None),
            };
            self.0.fetchRemindersMatchingPredicate_completion(&which, &done);
        }
        found.recv_timeout(FETCH).ok().flatten().ok_or_else(|| "The to-dos couldn't be read.".to_owned())
    }

    fn create_todo(&self, new: &Todo) -> Result<Todo, String> {
        let list = self.place(Kind::Todos, Some(new.list.as_str()).filter(|name| !name.is_empty()))?;
        unsafe {
            let made = EKReminder::reminderWithEventStore(&self.0);
            put(&made, Some(&new.title), None, Some(&new.notes));
            made.setCalendar(Some(&list));
            if let Some(due) = new.due {
                made.setDueDateComponents(Some(&components(due)));
                // Without one, Reminders stays silent at that time.
                if let Moment::At(at, _) = due {
                    made.addAlarm(&EKAlarm::alarmWithAbsoluteDate(&date(at)));
                }
            }
            self.0.saveReminder_commit_error(&made, true).map_err(|error| said(&error))?;
            Ok(todo(&made))
        }
    }

    fn complete_todo(&self, id: &str) -> Result<Option<Todo>, String> {
        unsafe {
            let Some(found) = self.0.calendarItemWithIdentifier(&NSString::from_str(id)).and_then(|item| item.downcast::<EKReminder>().ok()) else { return Ok(None) };
            found.setCompleted(true);
            self.0.saveReminder_commit_error(&found, true).map_err(|error| said(&error))?;
            Ok(Some(todo(&found)))
        }
    }
}
