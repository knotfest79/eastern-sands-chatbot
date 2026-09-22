(function() {
  'use strict';

  /* ---- Sticky header ---- */
  const header = document.getElementById('siteHeader');
  if (header) {
    const forceSolidHeader = document.body.classList.contains('chat-page-body');
    function updateHeader() {
      if (forceSolidHeader) {
        header.classList.remove('site-header--transparent');
        header.classList.add('site-header--solid');
        return;
      }
      if (window.scrollY > 80) {
        header.classList.remove('site-header--transparent');
        header.classList.add('site-header--solid');
      } else {
        header.classList.remove('site-header--solid');
        header.classList.add('site-header--transparent');
      }
    }
    window.addEventListener('scroll', updateHeader, { passive: true });
    updateHeader();
  }

  /* ---- Fullscreen nav ---- */
  const nav = document.getElementById('fullscreenNav');
  const openBtn = document.getElementById('menuOpen');
  const closeBtn = document.getElementById('menuClose');
  let focusTrap = null;

  function openMenu() {
    if (!nav) return;
    nav.classList.add('is-open');
    document.body.style.overflow = 'hidden';
    if (closeBtn) closeBtn.focus();
    const focusable = nav.querySelectorAll('a, button, [tabindex]');
    const first = focusable[0];
    const last = focusable[focusable.length - 1];
    focusTrap = function(e) {
      if (e.key === 'Tab') {
        if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
        else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
      }
    };
    nav.addEventListener('keydown', focusTrap);
  }

  function closeMenu() {
    if (!nav) return;
    nav.classList.remove('is-open');
    document.body.style.overflow = '';
    if (focusTrap) nav.removeEventListener('keydown', focusTrap);
    if (openBtn) openBtn.focus();
  }

  if (openBtn) openBtn.addEventListener('click', openMenu);
  if (closeBtn) closeBtn.addEventListener('click', closeMenu);
  document.addEventListener('keydown', function(e) {
    if (e.key === 'Escape' && nav && nav.classList.contains('is-open')) closeMenu();
  });
  if (nav) {
    nav.querySelectorAll('.fullscreen-nav-link, .fullscreen-nav-secondary a').forEach(function(link) {
      link.addEventListener('click', closeMenu);
    });
  }

  /* ---- Scroll reveal ---- */
  const reveals = document.querySelectorAll('.reveal');
  if (reveals.length) {
    const observer = new IntersectionObserver(function(entries) {
      entries.forEach(function(entry) {
        if (entry.isIntersecting) {
          entry.target.classList.add('is-visible');
          observer.unobserve(entry.target);
        }
      });
    }, { threshold: 0.12, rootMargin: '0px 0px -40px 0px' });
    reveals.forEach(function(el) { observer.observe(el); });
  }

  /* ---- FAQ accordion ---- */
  document.querySelectorAll('.faq-question').forEach(function(btn) {
    btn.addEventListener('click', function() {
      const item = this.closest('.faq-item');
      const answer = item.querySelector('.faq-answer');
      const isOpen = item.classList.contains('is-open');

      // close all
      document.querySelectorAll('.faq-item.is-open').forEach(function(open) {
        open.classList.remove('is-open');
        open.querySelector('.faq-answer').style.maxHeight = '0';
      });

      if (!isOpen) {
        item.classList.add('is-open');
        answer.style.maxHeight = answer.scrollHeight + 'px';
      }
    });
  });

  /* ---- Gallery lightbox ---- */
  const lightbox = document.getElementById('lightbox');
  const lightboxImg = document.getElementById('lightboxImg');
  const lightboxClose = document.getElementById('lightboxClose');

  document.querySelectorAll('.gallery-item').forEach(function(item) {
    item.addEventListener('click', function() {
      const img = this.querySelector('img');
      if (lightbox && lightboxImg && img) {
        lightboxImg.src = img.src;
        lightboxImg.alt = img.alt;
        lightbox.classList.add('is-open');
        document.body.style.overflow = 'hidden';
      }
    });
  });

  function closeLightbox() {
    if (lightbox) {
      lightbox.classList.remove('is-open');
      document.body.style.overflow = '';
    }
  }

  if (lightboxClose) lightboxClose.addEventListener('click', closeLightbox);
  if (lightbox) lightbox.addEventListener('click', function(e) {
    if (e.target === lightbox) closeLightbox();
  });
  document.addEventListener('keydown', function(e) {
    if (e.key === 'Escape' && lightbox && lightbox.classList.contains('is-open')) closeLightbox();
  });

  /* ---- Room detail gallery thumbs ---- */
  const mainImg = document.querySelector('.room-detail-gallery .main-img img');
  document.querySelectorAll('.room-detail-gallery .thumb').forEach(function(thumb) {
    thumb.addEventListener('click', function() {
      if (mainImg) {
        const img = this.querySelector('img');
        mainImg.src = img.src;
        mainImg.alt = img.alt;
        document.querySelectorAll('.room-detail-gallery .thumb').forEach(function(t) { t.classList.remove('active'); });
        this.classList.add('active');
      }
    });
  });

  /* ---- Active nav link ---- */
  const currentPage = window.location.pathname.split('/').pop() || 'index.html';
  document.querySelectorAll('.fullscreen-nav-link').forEach(function(link) {
    link.classList.remove('is-active');
    const href = link.getAttribute('href');
    if (href === currentPage || (currentPage === 'index.html' && (href === 'index.html' || href === '#'))) {
      link.classList.add('is-active');
    }
  });

})();
