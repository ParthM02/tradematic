function enhanceSelect(select) {
  const wrapper = document.createElement('div');
  wrapper.className = 'custom-select';
  select.parentNode.insertBefore(wrapper, select);
  wrapper.append(select);
  select.hidden = true;
  const trigger = document.createElement('button');
  trigger.type = 'button';
  trigger.className = 'select-trigger';
  trigger.id = select.id + '-trigger';
  trigger.setAttribute('role', 'combobox');
  trigger.setAttribute('aria-haspopup', 'listbox');
  trigger.setAttribute('aria-expanded', 'false');
  const label = document.querySelector(`label[for="${select.id}"]`);
  if (label) {label.htmlFor = trigger.id; label.id = select.id + '-label'; trigger.setAttribute('aria-labelledby', label.id + ' ' + trigger.id);}
  const list = document.createElement('div');
  list.className = 'select-menu'; list.id = select.id + '-menu';
  list.setAttribute('role', 'listbox'); list.hidden = true;
  if (label) list.setAttribute('aria-labelledby', label.id);
  trigger.setAttribute('aria-controls', list.id);
  wrapper.append(trigger, list);
  let active = select.selectedIndex;
  const options = [...select.options].map((option, index) => {
    const item = document.createElement('div');
    item.id = select.id + '-option-' + index;
    item.className = 'select-option'; item.setAttribute('role', 'option');
    item.textContent = option.textContent; list.append(item);
    item.addEventListener('click', () => { choose(index); trigger.focus(); });
    item.addEventListener('mousemove', () => { active = index; refresh(); });
    return item;
  });
  function refresh() {
    trigger.textContent = select.options[select.selectedIndex].textContent;
    trigger.setAttribute('aria-activedescendant', options[active].id);
    options.forEach((item, index) => {
      item.setAttribute('aria-selected', String(index === select.selectedIndex));
      item.classList.toggle('is-active', index === active);
    });
  }
  function close() { list.hidden = true; trigger.setAttribute('aria-expanded', 'false'); }
  function open() {
    document.querySelectorAll('.custom-select').forEach(other => {
      if (other !== wrapper) { other.querySelector('.select-menu').hidden = true; other.querySelector('.select-trigger').setAttribute('aria-expanded', 'false'); }
    });
    active = select.selectedIndex; refresh(); list.hidden = false; trigger.setAttribute('aria-expanded', 'true');
  }
  function choose(index) {
    select.selectedIndex = index; active = index; refresh(); close();
    select.dispatchEvent(new Event('change', {bubbles: true}));
  }
  trigger.addEventListener('click', () => list.hidden ? open() : close());
  trigger.addEventListener('keydown', event => {
    if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
      event.preventDefault();
      if (list.hidden) open();
      else { active = Math.max(0, Math.min(options.length - 1, active + (event.key === 'ArrowDown' ? 1 : -1))); refresh(); options[active].scrollIntoView({block: 'nearest'}); }
    } else if ((event.key === 'Enter' || event.key === ' ') && !list.hidden) {
      event.preventDefault(); choose(active);
    } else if (event.key === 'Escape' && !list.hidden) { event.preventDefault(); close(); }
    else if (event.key === 'Tab') close();
  });
  document.addEventListener('click', event => { if (!wrapper.contains(event.target)) close(); });
  select.addEventListener('change', () => { active = select.selectedIndex; refresh(); });
  refresh();
}
document.querySelectorAll('#viewer-controls select:not(#market)').forEach(enhanceSelect);
