//! Times as the calendar tools give and take them (docs/architecture/capabilities.md "Device tools"): local ISO times with
//! their offset, and plain dates for whole days.

/// Seconds east of UTC here, at an instant in ms.
pub type Zone<'a> = &'a dyn Fn(i64) -> i64;

const DAY: i64 = 86_400_000;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Moment {
    /// A day, counted from 1970-01-01.
    Day(i64),
    /// An instant in ms, and whether its offset was written.
    At(i64, bool),
}

/// The day of a date, by the proleptic Gregorian calendar.
fn days(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let of_era = year - era * 400;
    let of_year = (153 * ((month + 9) % 12) + 2) / 5 + day - 1;
    era * 146_097 + of_era * 365 + of_era / 4 - of_era / 100 + of_year - 719_468
}

/// The date of a day: year, month, day.
pub fn date(day: i64) -> (i64, i64, i64) {
    let day = day + 719_468;
    let era = day.div_euclid(146_097);
    let of_era = day - era * 146_097;
    let year = (of_era - of_era / 1460 + of_era / 36_524 - of_era / 146_096) / 365;
    let of_year = of_era - (365 * year + year / 4 - year / 100);
    let month = (5 * of_year + 2) / 153;
    let (day, month) = (of_year - (153 * month + 2) / 5 + 1, if month < 10 { month + 3 } else { month - 9 });
    (year + era * 400 + i64::from(month <= 2), month, day)
}

/// When a clock here shows these ms since 1970. One that is skipped as clocks change is an hour later, one shown twice
/// the first time.
pub fn instant(wall: i64, zone: Zone) -> i64 {
    let shows = |at: i64| at + zone(at) * 1000 == wall;
    // By the offset of the day before, and by the one it is then.
    let before = wall - zone(wall - DAY) * 1000;
    let after = wall - zone(before) * 1000;
    if !shows(before) && shows(after) { after } else { before }
}

pub fn midnight(day: i64, zone: Zone) -> i64 {
    instant(day * DAY, zone)
}

/// The day it is here at an instant.
pub fn day_of(at: i64, zone: Zone) -> i64 {
    (at + zone(at) * 1000).div_euclid(DAY)
}

pub fn write_day(day: i64) -> String {
    let (year, month, day) = date(day);
    format!("{year:04}-{month:02}-{day:02}")
}

pub fn write(at: i64, zone: Zone) -> String {
    let offset = zone(at);
    let minute = (at + offset * 1000).rem_euclid(DAY) / 60_000;
    let (sign, east) = (if offset < 0 { '-' } else { '+' }, offset.abs() / 60);
    format!("{}T{:02}:{:02}{sign}{:02}:{:02}", write_day(day_of(at, zone)), minute / 60, minute % 60, east / 60, east % 60)
}

pub fn parse(text: &str, zone: Zone) -> Option<Moment> {
    let text = text.trim();
    let number = |text: &str, digits: usize| (text.len() == digits && text.bytes().all(|b| b.is_ascii_digit())).then(|| text.parse::<i64>().ok()).flatten();
    let (date_text, rest) = (text.get(..10)?, text.get(10..)?);
    let mut parts = date_text.split('-');
    let (year, month, day) = (number(parts.next()?, 4)?, number(parts.next()?, 2)?, number(parts.next()?, 2)?);
    let day_number = days(year, month, day);
    if parts.next().is_some() || date(day_number) != (year, month, day) {
        return None;
    }
    if rest.is_empty() {
        return Some(Moment::Day(day_number));
    }
    let rest = rest.strip_prefix('T')?;
    let (clock, offset) = match rest.find(['Z', '+', '-']) {
        Some(at) if &rest[at..] == "Z" => (&rest[..at], Some(0)),
        Some(at) => {
            let (hours, minutes) = rest[at + 1..].split_once(':')?;
            let (hours, minutes) = (number(hours, 2).filter(|h| *h <= 14)?, number(minutes, 2).filter(|m| *m < 60)?);
            (&rest[..at], Some((hours * 60 + minutes) * if rest.as_bytes()[at] == b'-' { -60_000 } else { 60_000 }))
        }
        None => (rest, None),
    };
    // Fractions of a second say nothing here.
    let mut parts = clock.split('.').next()?.split(':');
    let (hour, minute) = (number(parts.next()?, 2).filter(|h| *h < 24)?, number(parts.next()?, 2).filter(|m| *m < 60)?);
    let second = parts.next().map_or(Some(0), |s| number(s, 2).filter(|s| *s < 60))?;
    if parts.next().is_some() {
        return None;
    }
    let wall = day_number * DAY + (hour * 3600 + minute * 60 + second) * 1000;
    Some(match offset {
        Some(offset) => Moment::At(wall - offset, true),
        None => Moment::At(instant(wall, zone), false),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Berlin in 2026: summer time from March 29 to October 25, both at 01:00 UTC.
    pub fn berlin(at: i64) -> i64 {
        if (1_774_746_000_000..1_792_890_000_000).contains(&at) { 7200 } else { 3600 }
    }

    #[test]
    fn times_are_local_and_keep_their_instant() {
        let at = |text: &str| parse(text, &berlin).unwrap();
        assert_eq!(at("2026-12-28"), Moment::Day(20_815));
        assert_eq!(at("2026-12-28T09:30"), at("2026-12-28T09:30:00"));
        let Moment::At(winter, false) = at("2026-12-28T09:30") else { panic!() };
        assert_eq!(write(winter, &berlin), "2026-12-28T09:30+01:00");
        assert_eq!(at("2026-12-28T08:30:00Z"), Moment::At(winter, true));
        assert_eq!(at("2026-12-28T03:30:00.123-05:00"), Moment::At(winter, true));
        let Moment::At(summer, _) = at("2026-07-01T00:15") else { panic!() };
        assert_eq!((write(summer, &berlin), day_of(summer, &berlin)), ("2026-07-01T00:15+02:00".into(), days(2026, 7, 1)));
        // The hour that is skipped, and the one that comes twice.
        let clock = |text: &str| match at(text) {
            Moment::At(at, _) => write(at, &berlin),
            Moment::Day(_) => panic!(),
        };
        assert_eq!(clock("2026-03-29T02:30"), "2026-03-29T03:30+02:00");
        assert_eq!(clock("2026-10-25T02:30"), "2026-10-25T02:30+02:00");
        assert_eq!(write(midnight(days(2026, 3, 29), &berlin), &berlin), "2026-03-29T00:00+01:00");
        for bad in ["", "tomorrow", "2026-02-29", "2026-13-01", "2026-1-1", "2026-12-28T", "2026-12-28T24:00", "2026-12-28T09:30+1", "2026-12-28 09:30", "2026-12-28T09:30:00:00", "2026-12-28T09:30é"] {
            assert_eq!(parse(bad, &berlin), None, "{bad}");
        }
        for day in [-719_468, -1, 0, 59, 11_016, 20_815, 2_932_896] {
            let (year, month, of_month) = date(day);
            assert_eq!(days(year, month, of_month), day);
        }
    }
}
