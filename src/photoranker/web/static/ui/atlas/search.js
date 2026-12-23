// Составные запросы разбираются на устройстве. Имена из навигатора и язык
// умных альбомов обрабатываются отдельно. Неизвестные условия не отбрасываем.
export function phraseSearch(model, input) {
  const normalize = value => value.toLowerCase().replaceAll('ё', 'е'); // i18n: нет — поиск без различия е/ё
  let text = normalize(input).replace(/[,!.?]/g, ' ').trim();
  const tests = [];
  const people = model.raw?.photos?.people ?? [];
  function take(expression, predicate) {
    if (!expression.test(text)) return;
    text = text.replace(expression, ' ');
    tests.push(predicate);
  }
  take(/без людей|без человек[а]?|no people|without people/, i => people[i]?.[0] === 0);
  take(/люд[а-я]*|человек[а-я]*|people|persons?/, i => people[i]?.[0] > 0);
  take(/открыт[а-я]* глаз[а-я]*|глаза открыты|open eyes/, i => people[i]?.[1] > 0 && people[i][2] === 0);
  take(/закрыт[а-я]* глаз[а-я]*|глаза закрыты|closed eyes/, i => people[i]?.[2] > 0);
  take(/улыб[а-я]*|smil(?:es?|ing)/, i => people[i]?.[3] > 0);
  take(/без брака|without rejects/, i => model.decisionNames[model.decision[i]] !== 'reject');
  take(/без смаза|without blur/, i => !model.findings[i].some(f => /^(blur|focus)\./.test(f)));
  take(/нерезк[а-я]*|смаз[а-я]*|blurry/, i => model.findings[i].some(f => /^(blur|focus)\./.test(f)));
  take(/(?:хорош[а-я]* )?резк[а-я]*|sharp(?:ness)?/, i => model.sharpness[i] >= 0.85 && !model.findings[i].some(f => /^(blur|focus)\./.test(f)));
  take(/оставлен[а-я]*|отобран[а-я]*|picks?|kept/, i => model.pick[i]);
  take(/лучш[а-я]*|best/, i => model.decisionNames[model.decision[i]] === 'best');
  take(/брак[а-я]*|отклонен[а-я]*|reject(?:ed)?/, i => model.decisionNames[model.decision[i]] === 'reject');
  const rating = /(?:от |at least )?([1-5])\s*(?:звезд[а-я]*|stars?|★)/;
  const stars = text.match(rating);
  if (stars) take(rating, i => model.rating[i] >= Number(stars[1]));
  const hour = i => new Date(model.t[i] * 1000).getUTCHours();
  take(/вечер[а-я]*|evening/, i => hour(i) >= 17 && hour(i) < 22);
  take(/утр[а-я]*|morning/, i => hour(i) >= 5 && hour(i) < 12);
  take(/ноч[а-я]*|night/, i => hour(i) >= 22 || hour(i) < 5);
  take(/днем|дневн[а-я]*|daytime/, i => hour(i) >= 12 && hour(i) < 17);
  take(/вертикальн[а-я]*|vertical/, i => model.h[i] > model.w[i]);
  take(/горизонтальн[а-я]*|horizontal/, i => model.w[i] > model.h[i]);
  const names = model.groups.map(g => normalize(g.name));
  const tagged = (i, pattern) => model.photoGroups[i].some(k => pattern.test(names[k]));
  take(/на улице|под открытым небом|outdoors?/, i => tagged(i, /улиц|парк|пейзаж|город|закат|природ|street|landscape|city|sunset|nature|outdoor/));
  const stop = /^(покажи|найди|снимки|снимок|фото|фотографии|кадры|где|есть|с|со|в|на|и|show|find|photos?|of|the|with|in|and|me|good)$/;
  const tokens = text.split(/\s+/).filter(w => w && !stop.test(w));
  if (!tests.length) return null;
  for (const word of tokens) {
    const matches = new Set();
    names.forEach((name, k) => { if (name.includes(word)) matches.add(k); });
    if (!matches.size) return [];
    tests.push(i => model.photoGroups[i].some(k => matches.has(k)));
  }
  const found = [];
  for (let i = 0; i < model.n; i++) {
    if (model.visible[i] && tests.every(test => test(i))) found.push(i);
  }
  return found;
}
